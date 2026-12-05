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

import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;

/**
 * The derived per-output parity bounds of the 10 PEFT (parameter-efficient fine-tuning) ops with a
 * composite KernelSpec row: lora_matmul(_bp), loha_matmul(_bp), lokr_matmul(_bp),
 * dora_matmul(_bp), multi_lora_matmul(_bp). One place, used by both
 * {@link PeftMatmulLaneParityTest} (its hand-built operands) and
 * {@link KernelCatalogComparison} (the generic catalog harness's operands).
 *
 * <p>Every op here chains 2-4 GEMM-shaped CONTRACTs through elementwise combine/Hadamard/
 * Kronecker/normalize steps before producing its final output(s), so -- exactly like
 * {@code matmul_bp}/{@code matmul_bp_bp} in {@link BackpropLossLaneParityTest} -- every output is
 * held to {@link MatmulContractionBound}, never raw-bit equality. Each bound here is assembled by
 * propagating an upstream GEMM's own {@link MatmulContractionBound#bound} through every later step
 * via the step's own derivative (product rule for a Hadamard multiply, quotient rule for a divide,
 * the triangle inequality for an add/subtract/reduction-sum), always evaluated against an exact
 * DOUBLE-precision reference computed here with the SAME formula sequence the native op itself runs
 * (confirmed against each op's own generic/nn/*.cpp source, not guessed). This is the same "sum of
 * each contraction's own bound" principle {@code matmul_bp_bp}'s own test already establishes for an
 * additive two-GEMM combine, generalized to chains and to the Hadamard/Kronecker/normalize steps
 * these ops also use.
 *
 * <p>Every method takes the op's operands in the op's own input order, then the op's own arguments
 * (scaling, transposeWeight, eps, ...) and the unit roundoff {@code u}
 * ({@link MatmulContractionBound#unitRoundoff}) of the dtype the operands are held in. It returns
 * the per-output bounds, in the op's own output order, each a DOUBLE array shaped like that output
 * (up to the element-order-preserving reshapes noted per method, which {@link
 * MatmulContractionBound#assertWithin} ignores: it compares in 'c' order). It returns {@code null}
 * when the arguments select a variant whose bound has not been derived (named per method) -- a
 * caller must treat that as "no derived bound", never substitute another formula.
 */
public final class PeftMatmulBound {

    private PeftMatmulBound() {
    }

    private static INDArray exact(INDArray x) {
        return x.castTo(DataType.DOUBLE);
    }

    private static INDArray abs(INDArray x) {
        return Transforms.abs(x, true);
    }

    /**
     * lora_matmul.cpp and loha_matmul.cpp skip {@code applyScalar(Multiply, scaling)} entirely when
     * {@code std::abs(scaling-1.0)<1e-9} (lora_matmul.cpp:127, loha_matmul.cpp:106-115): no extra
     * scalar-multiply rounding step at all, so the unscaled bound is the exact one there.
     */
    private static boolean skipsScalarMultiply(double scaling) {
        return Math.abs(scaling - 1.0) < 1e-9;
    }

    /**
     * Error bound for a value native computes UNSCALED first (error bound {@code unscaledBound}
     * around the double-precision exact value {@code exactUnscaledValue}), then scales by its own,
     * separate {@code applyScalar(Multiply, scaling)} rounding step -- lora_matmul.cpp,
     * loha_matmul.cpp and both their _bp counterparts all do exactly this at every scaled output
     * (see each call site below for which value plays {@code exactUnscaledValue} there).
     *
     * <p>Let {@code L} be the value actually stored before scaling (so {@code |L -
     * exactUnscaledValue| <= unscaledBound}), and {@code fl(s*L) = s*L*(1+d)} for some
     * {@code |d| <= u} (a correctly-rounded scalar multiply-and-store). Then
     * <pre>
     *   |fl(s*L) - s*exactUnscaledValue| = |s*(L - exactUnscaledValue) + s*L*d|
     *                                   &lt;= |s|*unscaledBound + |s|*|L|*u
     *                                   &lt;= |s|*unscaledBound + |s|*(|exactUnscaledValue|+unscaledBound)*u
     *                                    = |s|*unscaledBound*(1+u) + |s|*u*|exactUnscaledValue|
     * </pre>
     * using {@code |L| &lt;= |exactUnscaledValue| + unscaledBound} (triangle inequality). For
     * {@code s} a power of two (e.g. 0.5) the scalar multiply is itself exact and the extra
     * {@code u} term is genuinely zero -- harmless slack, not a hidden weakening of the bound; for
     * a non-dyadic {@code s} (e.g. 0.3) that term is real and necessary.
     */
    private static INDArray scaledBound(INDArray unscaledBound, INDArray exactUnscaledValue, double scaling,
                                        double u) {
        double as = Math.abs(scaling);
        return unscaledBound.mul(as * (1.0 + u)).add(abs(exactUnscaledValue).mul(as * u));
    }

    // ======================================================================
    // 1. lora_matmul -- output = input@weight^T + scaling*((input@loraA^T)@loraB^T)
    //    (lora_matmul.cpp:37-152; scaling = T_ARG(0) default 1.0 :49, transposeWeight = B_ARG(0)
    //    default true :50)
    // ======================================================================

    /**
     * lora_matmul: operands (input [B,K], weight [N,K] or, when {@code !transposeWeight}, [K,N],
     * loraA [R,K], loraB [N,R]). Output 0: {@code [B,N]}.
     *
     * <p>input@weight^T + (input@loraA^T)@loraB^T, propagated through the chained second GEMM.
     * transposeWeight=false: weight is physically [in_features,out_features] = [K,N]
     * (lora_matmul.cpp:63, outFeatures = weight->sizeAt(1) when !transposeWeight), so base =
     * input@weight with NO transpose (lora_matmul.cpp:91-96) -- everything else (temp1/loraOut) is
     * transposeWeight-independent. ADR-0156 v3's kLoraMatmulGraph (impl/RowGraph.cpp) reads this
     * flag as PARENT_BARG(0) into the base GEMM node's transRight iArg.
     *
     * <p>scaling != 1.0 (1.0 is special-cased in lora_matmul.cpp's combine step to skip
     * applyScalar(Multiply, scaling) entirely): output = base + fl(scaling * L), L =
     * (input@loraA^T)@loraB^T; {@link #scaledBound} derives the extra rounding the explicit scalar
     * multiply introduces.
     *
     * <p>A rank-3 [B_outer,S,K] input folds to the same [B_outer*S,K] row count
     * buildLoraMatmulComposition's foldLeading reshape produces; pass the folded rank-2 input and
     * fold the compared output the same way.
     */
    public static INDArray[] loraMatmul(INDArray input, INDArray weight, INDArray loraA, INDArray loraB,
                                        double scaling, boolean transposeWeight, double u) {
        INDArray inputD = exact(input), loraAD = exact(loraA), loraBD = exact(loraB);
        INDArray baseBound = MatmulContractionBound.bound(input, weight, false, transposeWeight, false, 1.0, u);
        INDArray temp1Bound = MatmulContractionBound.bound(input, loraA, false, true, false, 1.0, u);
        INDArray exactTemp1 = Nd4j.matmul(inputD, loraAD, false, true, false);
        INDArray propagated = Nd4j.matmul(temp1Bound, abs(loraBD), false, true, false);
        INDArray finalGemmBound = MatmulContractionBound.bound(exactTemp1, loraB, false, true, false, 1.0, u);
        if (skipsScalarMultiply(scaling)) {
            return new INDArray[]{baseBound.add(propagated).add(finalGemmBound)};
        }
        INDArray unscaledLoraBound = propagated.add(finalGemmBound);
        INDArray exactL = Nd4j.matmul(exactTemp1, loraBD, false, true, false);
        return new INDArray[]{baseBound.add(scaledBound(unscaledLoraBound, exactL, scaling, u))};
    }

    // ======================================================================
    // 2. lora_matmul_bp (lora_matmul.cpp:187-349; scaling :209, transposeWeight :210):
    //    dLdInput = dLdOut@weight + scaling*((dLdOut@loraB)@loraA)
    //    dLdWeight = dLdOut^T@input
    //    dLdLoraA = scaling*(temp^T@input), temp = dLdOut@loraB
    //    dLdLoraB = scaling*(dLdOut^T@temp1), temp1 = input@loraA^T
    // ======================================================================

    /**
     * lora_matmul_bp: operands (input [B,K], weight [N,K] or [K,N], loraA [R,K], loraB [N,R],
     * dLdOut [B,N]). Outputs: 0 dLdInput [B,K], 1 dLdWeight (same shape as weight), 2 dLdLoraA
     * [R,K], 3 dLdLoraB [N,R].
     *
     * <p>Unlike the forward, lora_matmul_bp's applyScalar(Multiply, scaling) on
     * dLdInputLora2d/dLdLoraA/dLdLoraB (lora_matmul.cpp:296,309,332) runs UNCONDITIONALLY (no
     * scaling==1.0 skip there) -- but multiplying by exactly 1.0 is itself an exact IEEE754
     * operation, so the unscaled bound is exact at scaling==1.0; only a real {@code scaling} needs
     * {@link #scaledBound}. dLdWeight never carries scaling at all (lora_matmul.cpp never
     * multiplies it).
     *
     * <p>transposeWeight=false: weight is physically [in_features,out_features] (lora_matmul.cpp:63,
     * 214). dLdInput's BASE term reads weight^T via an explicit view-transpose (lora_matmul.cpp:245-253
     * -- transposeY=true below). dLdWeight is NOT a transpose of the transposeWeight=true GEMM's
     * result: it is a genuinely independent GEMM with swapped/guarded operands, input^T@dLdOut
     * instead of dLdOut^T@input (lora_matmul.cpp:266-274) -- (A^T@B)^T == B^T@A makes the two
     * numerically identical, but the lane computes this branch through its own guarded-operand
     * RowGraph node, not a transpose node. The LoRA path (temp/dLdInputLora/dLdLoraA/dLdLoraB)
     * never touches weight, so those bounds are transposeWeight-independent.
     */
    public static INDArray[] loraMatmulBackward(INDArray input, INDArray weight, INDArray loraA, INDArray loraB,
                                                INDArray dLdOut, double scaling, boolean transposeWeight,
                                                double u) {
        boolean unit = skipsScalarMultiply(scaling);
        INDArray inputD = exact(input);
        INDArray loraAD = exact(loraA), loraBD = exact(loraB), dLdOutD = exact(dLdOut);

        INDArray tempBound = MatmulContractionBound.bound(dLdOut, loraB, false, false, false, 1.0, u);
        INDArray exactTemp = Nd4j.matmul(dLdOutD, loraBD, false, false, false);
        INDArray temp1Bound = MatmulContractionBound.bound(input, loraA, false, true, false, 1.0, u);
        INDArray exactTemp1 = Nd4j.matmul(inputD, loraAD, false, true, false);

        INDArray dInputBase = MatmulContractionBound.bound(dLdOut, weight, false, !transposeWeight, false, 1.0, u);
        INDArray dInputPropagated = Nd4j.matmul(tempBound, abs(loraAD), false, false, false);
        INDArray dInputFinal = MatmulContractionBound.bound(exactTemp, loraA, false, false, false, 1.0, u);
        INDArray dInputBound;
        if (unit) {
            dInputBound = dInputBase.add(dInputPropagated).add(dInputFinal);
        } else {
            INDArray dInputLoraUnscaledBound = dInputPropagated.add(dInputFinal);
            INDArray exactDInputLora = Nd4j.matmul(exactTemp, loraAD, false, false, false);
            dInputBound = dInputBase.add(scaledBound(dInputLoraUnscaledBound, exactDInputLora, scaling, u));
        }

        INDArray dWeightBound = transposeWeight
                ? MatmulContractionBound.bound(dLdOut, input, true, false, false, 1.0, u)
                : MatmulContractionBound.bound(input, dLdOut, true, false, false, 1.0, u);

        INDArray dLoraAPropagated = Nd4j.matmul(tempBound, abs(inputD), true, false, false);
        INDArray dLoraAFinal = MatmulContractionBound.bound(exactTemp, input, true, false, false, 1.0, u);
        INDArray dLoraABound;
        if (unit) {
            dLoraABound = dLoraAPropagated.add(dLoraAFinal);
        } else {
            INDArray dLoraAUnscaledBound = dLoraAPropagated.add(dLoraAFinal);
            INDArray exactDLoraA = Nd4j.matmul(exactTemp, inputD, true, false, false);
            dLoraABound = scaledBound(dLoraAUnscaledBound, exactDLoraA, scaling, u);
        }

        INDArray dLoraBPropagated = Nd4j.matmul(abs(dLdOutD), temp1Bound, true, false, false);
        INDArray dLoraBFinal = MatmulContractionBound.bound(dLdOut, exactTemp1, true, false, false, 1.0, u);
        INDArray dLoraBBound;
        if (unit) {
            dLoraBBound = dLoraBPropagated.add(dLoraBFinal);
        } else {
            INDArray dLoraBUnscaledBound = dLoraBPropagated.add(dLoraBFinal);
            INDArray exactDLoraB = Nd4j.matmul(dLdOutD, exactTemp1, true, false, false);
            dLoraBBound = scaledBound(dLoraBUnscaledBound, exactDLoraB, scaling, u);
        }

        return new INDArray[]{dInputBound, dWeightBound, dLoraABound, dLoraBBound};
    }

    // ======================================================================
    // 3. loha_matmul -- output = input@weight^T + scaling*(input@lohaDelta^T),
    //    lohaDelta = (lohaB1@lohaA1) ⊙ (lohaB2@lohaA2)  (loha_matmul.cpp:37-124;
    //    scaling = T_ARG(0) default 1.0 :51, transposeWeight = B_ARG(0) default true :52)
    // ======================================================================

    private static final class LohaDelta {
        final INDArray exactProd1, exactProd2, exactDelta, prod1Bound, prod2Bound, deltaBound;

        LohaDelta(INDArray lohaA1, INDArray lohaB1, INDArray lohaA2, INDArray lohaB2, double u) {
            INDArray a1 = exact(lohaA1), b1 = exact(lohaB1), a2 = exact(lohaA2), b2 = exact(lohaB2);
            exactProd1 = Nd4j.matmul(b1, a1, false, false, false);
            exactProd2 = Nd4j.matmul(b2, a2, false, false, false);
            exactDelta = exactProd1.mul(exactProd2);
            prod1Bound = MatmulContractionBound.bound(lohaB1, lohaA1, false, false, false, 1.0, u);
            prod2Bound = MatmulContractionBound.bound(lohaB2, lohaA2, false, false, false, 1.0, u);
            deltaBound = abs(exactProd1).mul(prod2Bound).add(abs(exactProd2).mul(prod1Bound));
        }
    }

    /**
     * loha_matmul: operands (input [B,K], weight [N,K] or [K,N], lohaA1 [D,K], lohaB1 [N,D],
     * lohaA2 [D,K], lohaB2 [N,D]). Output 0: {@code [B,N]}.
     *
     * <p>transposeWeight=false: weight is physically [in_features,out_features] (loha_matmul.cpp:70-71),
     * so base = input@weight with NO transpose. ADR-0156 v3's kLohaMatmulGraph (impl/RowGraph.cpp)
     * reads this flag into the base GEMM node's transRight iArg the same way kLoraMatmulGraph does.
     *
     * <p>scaling != 1.0: the same applyScalar(Multiply, scaling)-skipped-at-exactly-1.0 combine step
     * as lora_matmul (loha_matmul.cpp:106-115), so {@link #scaledBound} applies to the loha
     * contribution exactly the way {@link #loraMatmul} applies it to the lora contribution.
     */
    public static INDArray[] lohaMatmul(INDArray input, INDArray weight, INDArray lohaA1, INDArray lohaB1,
                                        INDArray lohaA2, INDArray lohaB2, double scaling,
                                        boolean transposeWeight, double u) {
        LohaDelta delta = new LohaDelta(lohaA1, lohaB1, lohaA2, lohaB2, u);
        INDArray baseBound = MatmulContractionBound.bound(input, weight, false, transposeWeight, false, 1.0, u);
        INDArray propagated = Nd4j.matmul(abs(exact(input)), delta.deltaBound, false, true, false);
        INDArray finalGemmBound = MatmulContractionBound.bound(input, delta.exactDelta, false, true, false, 1.0, u);
        if (skipsScalarMultiply(scaling)) {
            return new INDArray[]{baseBound.add(propagated).add(finalGemmBound)};
        }
        INDArray unscaledContribBound = propagated.add(finalGemmBound);
        INDArray exactContrib = Nd4j.matmul(exact(input), delta.exactDelta, false, true, false);
        return new INDArray[]{baseBound.add(scaledBound(unscaledContribBound, exactContrib, scaling, u))};
    }

    // ======================================================================
    // 4. loha_matmul_bp (loha_matmul.cpp:149-284; scaling :175, transposeWeight :176):
    //    dLdInput = dLdOut@weight + scaling*(dLdOut@lohaDelta)
    //    dLdWeight = dLdOutTimesInput, dLdOutTimesInput = dLdOut^T@input
    //    gradProd1 = scaling*(dLdOutTimesInput ⊙ prod2), gradProd2 = scaling*(dLdOutTimesInput ⊙ prod1)
    //    dLdLohaA1 = lohaB1^T@gradProd1, dLdLohaB1 = gradProd1@lohaA1^T
    //    dLdLohaA2 = lohaB2^T@gradProd2, dLdLohaB2 = gradProd2@lohaA2^T
    // ======================================================================

    /**
     * loha_matmul_bp: operands (input [B,K], weight [N,K] or [K,N], lohaA1 [D,K], lohaB1 [N,D],
     * lohaA2 [D,K], lohaB2 [N,D], dLdOut [B,N]). Outputs: 0 dLdInput [B,K], 1 dLdWeight (same shape
     * as weight), 2 dLdLohaA1 [D,K], 3 dLdLohaB1 [N,D], 4 dLdLohaA2 [D,K], 5 dLdLohaB2 [N,D].
     *
     * <p>scaling != 1.0: unlike lora_matmul_bp (where scaling is the LAST step on a finished
     * gradient), loha_matmul_bp's applyScalar(Multiply, scaling) lands on the INTERMEDIATE
     * gradProd1/gradProd2 (loha_matmul.cpp:242,244), which THEN each feed one more exact-weight GEMM
     * (dLdLohaA1=B1^T@gradProd1, dLdLohaB1=gradProd1@A1^T, symmetrically for A2/B2). So the scaled
     * quantity's own error ({@link #scaledBound} applied to the unscaled gradProd1/2 bound) is
     * propagated through that further GEMM exactly the way dLdOutTimesInput's error is propagated
     * through gradProd1/2 -- one more link added to the same chain, using the scaled value
     * (gradProd*Scaled's own exact double-precision value) as the GEMM's own rounding term's
     * operand. dLdInput's loha term is scaled the same (last-step) way lora_matmul_bp's dLdInput is.
     * dLdWeight is never scaled either way.
     *
     * <p>transposeWeight=false: weight is physically [in_features,out_features] (loha_matmul.cpp:71,
     * 174). dLdInput's BASE term uses transposeB=1 (loha_matmul.cpp:201 -- transposeY=true below).
     * dLdWeight is, unlike lora_matmul_bp, a PURE TRANSPOSE of the SAME already-computed
     * dLdOutTimesInput (loha_matmul.cpp:233-239: dLdOutTimesInputT = dLdOutTimesInput->transpose())
     * -- transpose() is an exact view/strided-copy with no floating-point rounding, so its bound is
     * exactly dotiBound's own entries at the transposed position, not a fresh GEMM bound.
     * gradProd1/gradProd2 and the four LoHa-component gradients never touch weight, so those bounds
     * (and dLdInput's own loha-term) are transposeWeight-independent.
     */
    public static INDArray[] lohaMatmulBackward(INDArray input, INDArray weight, INDArray lohaA1, INDArray lohaB1,
                                                INDArray lohaA2, INDArray lohaB2, INDArray dLdOut, double scaling,
                                                boolean transposeWeight, double u) {
        boolean unit = skipsScalarMultiply(scaling);
        LohaDelta delta = new LohaDelta(lohaA1, lohaB1, lohaA2, lohaB2, u);
        INDArray dLdOutD = exact(dLdOut), inputD = exact(input);

        INDArray dInputBase = MatmulContractionBound.bound(dLdOut, weight, false, !transposeWeight, false, 1.0, u);
        INDArray dInputLohaPropagated = Nd4j.matmul(abs(dLdOutD), delta.deltaBound, false, false, false);
        INDArray dInputLohaFinal = MatmulContractionBound.bound(dLdOut, delta.exactDelta, false, false, false, 1.0, u);
        INDArray dInputBound;
        if (unit) {
            dInputBound = dInputBase.add(dInputLohaPropagated).add(dInputLohaFinal);
        } else {
            INDArray dInputLohaUnscaledBound = dInputLohaPropagated.add(dInputLohaFinal);
            INDArray exactDInputLoha = Nd4j.matmul(dLdOutD, delta.exactDelta, false, false, false);
            dInputBound = dInputBase.add(scaledBound(dInputLohaUnscaledBound, exactDInputLoha, scaling, u));
        }

        INDArray exactDoti = Nd4j.matmul(dLdOutD, inputD, true, false, false);
        INDArray dotiBound = MatmulContractionBound.bound(dLdOut, input, true, false, false, 1.0, u);
        INDArray dWeightBound = transposeWeight ? dotiBound : dotiBound.transpose();

        INDArray exactGradProd1Unscaled = exactDoti.mul(delta.exactProd2);
        INDArray gradProd1UnscaledBound =
                abs(exactDoti).mul(delta.prod2Bound).add(abs(delta.exactProd2).mul(dotiBound));
        INDArray exactGradProd2Unscaled = exactDoti.mul(delta.exactProd1);
        INDArray gradProd2UnscaledBound =
                abs(exactDoti).mul(delta.prod1Bound).add(abs(delta.exactProd1).mul(dotiBound));
        INDArray exactGradProd1, gradProd1Bound, exactGradProd2, gradProd2Bound;
        if (unit) {
            exactGradProd1 = exactGradProd1Unscaled;
            gradProd1Bound = gradProd1UnscaledBound;
            exactGradProd2 = exactGradProd2Unscaled;
            gradProd2Bound = gradProd2UnscaledBound;
        } else {
            gradProd1Bound = scaledBound(gradProd1UnscaledBound, exactGradProd1Unscaled, scaling, u);
            exactGradProd1 = exactGradProd1Unscaled.mul(scaling);
            gradProd2Bound = scaledBound(gradProd2UnscaledBound, exactGradProd2Unscaled, scaling, u);
            exactGradProd2 = exactGradProd2Unscaled.mul(scaling);
        }

        INDArray dA1Propagated = Nd4j.matmul(abs(exact(lohaB1)), gradProd1Bound, true, false, false);
        INDArray dA1Final = MatmulContractionBound.bound(lohaB1, exactGradProd1, true, false, false, 1.0, u);
        INDArray dA1Bound = dA1Propagated.add(dA1Final);

        INDArray dB1Propagated = Nd4j.matmul(gradProd1Bound, abs(exact(lohaA1)), false, true, false);
        INDArray dB1Final = MatmulContractionBound.bound(exactGradProd1, lohaA1, false, true, false, 1.0, u);
        INDArray dB1Bound = dB1Propagated.add(dB1Final);

        INDArray dA2Propagated = Nd4j.matmul(abs(exact(lohaB2)), gradProd2Bound, true, false, false);
        INDArray dA2Final = MatmulContractionBound.bound(lohaB2, exactGradProd2, true, false, false, 1.0, u);
        INDArray dA2Bound = dA2Propagated.add(dA2Final);

        INDArray dB2Propagated = Nd4j.matmul(gradProd2Bound, abs(exact(lohaA2)), false, true, false);
        INDArray dB2Final = MatmulContractionBound.bound(exactGradProd2, lohaA2, false, true, false, 1.0, u);
        INDArray dB2Bound = dB2Propagated.add(dB2Final);

        return new INDArray[]{dInputBound, dWeightBound, dA1Bound, dB1Bound, dA2Bound, dB2Bound};
    }

    // ======================================================================
    // 5. lokr_matmul -- output = input@weight^T + input@lokrDelta^T,
    //    lokrDelta = reshape(permute(reshape(lokrC,[f1,f2,1,1]) * reshape(ba,[1,1,d1,d2]),
    //                [0,2,1,3]), [outFeatures,inFeatures]), ba = lokrB@lokrA
    //    (lokr_matmul.cpp:37-135; scaling = T_ARG(0) default 1.0 :50, transposeWeight =
    //    B_ARG(0) default true :51, factor1/factor2 = INT_ARG(0)/INT_ARG(1) :53-54)
    // ======================================================================

    private static final class LokrDelta {
        final INDArray exactBa, baBound, exactDelta, deltaBound;

        LokrDelta(INDArray lokrC, INDArray lokrA, INDArray lokrB, double u) {
            // Factor extents come from the operands themselves, so the square and non-square
            // shapes share this one reference.
            long f1 = lokrC.size(0), f2 = lokrC.size(1), d1 = lokrB.size(0), d2 = lokrA.size(1);
            INDArray cD = exact(lokrC), aD = exact(lokrA), bD = exact(lokrB);
            exactBa = Nd4j.matmul(bD, aD, false, false, false);
            baBound = MatmulContractionBound.bound(lokrB, lokrA, false, false, false, 1.0, u);
            INDArray cReshaped = cD.reshape('c', f1, f2, 1, 1);
            INDArray cReshapedAbs = abs(cReshaped);
            INDArray baReshaped = exactBa.reshape('c', 1, 1, d1, d2);
            INDArray baBoundReshaped = baBound.reshape('c', 1, 1, d1, d2);
            INDArray exactKronecker = cReshaped.mul(baReshaped);
            INDArray kroneckerBound = cReshapedAbs.mul(baBoundReshaped);
            exactDelta = exactKronecker.permute(0, 2, 1, 3).dup('c').reshape('c', f1 * d1, f2 * d2);
            deltaBound = kroneckerBound.permute(0, 2, 1, 3).dup('c').reshape('c', f1 * d1, f2 * d2);
        }
    }

    /**
     * lokr_matmul: operands (input [B,K], weight [N,K], lokrC [f1,f2], lokrA [DIM,d2], lokrB
     * [d1,DIM]) with {@code N = f1*d1}, {@code K = f2*d2}; the factors are read from the operands'
     * own shapes, which lokr_matmul.cpp requires to equal factor1/factor2. Output 0: {@code [B,N]}.
     *
     * <p>Only the {@code scaling == 1.0}, {@code transposeWeight == true} variant has a derived
     * bound; any other returns {@code null}.
     */
    public static INDArray[] lokrMatmul(INDArray input, INDArray weight, INDArray lokrC, INDArray lokrA,
                                        INDArray lokrB, double scaling, boolean transposeWeight, double u) {
        if (scaling != 1.0 || !transposeWeight) return null;
        LokrDelta delta = new LokrDelta(lokrC, lokrA, lokrB, u);
        INDArray baseBound = MatmulContractionBound.bound(input, weight, false, true, false, 1.0, u);
        INDArray propagated = Nd4j.matmul(abs(exact(input)), delta.deltaBound, false, true, false);
        INDArray finalGemmBound = MatmulContractionBound.bound(input, delta.exactDelta, false, true, false, 1.0, u);
        return new INDArray[]{baseBound.add(propagated).add(finalGemmBound)};
    }

    // ======================================================================
    // ADR-0141 case (3): the finite-terms magnitudes of the FORWARD rows' output. Each is the
    // largest magnitude FINITE terms alone reach in ANY accumulation feeding an output element:
    // the base GEMM, the (scaled) added contribution AND every earlier stage, because a stage
    // that overflows the FLOAT32 accumulator contaminates every output element that reads it.
    // MatmulContractionBound.Tolerance#overflowMask flags the elements whose magnitude passes the
    // accumulator's largest finite value; there +inf / -inf / NaN / a bounded value are all
    // legitimate readings (the summation order alone decides). Built over finiteAbs operands of
    // the same stages the bounds above use.
    // ======================================================================

    private static double[] flat(INDArray a) {
        return a.castTo(DataType.DOUBLE).dup('c').data().asDouble();
    }

    /** Per-row maxima of a [rows, cols] stage. */
    private static double[] rowMaxima(INDArray stage) {
        double[] values = flat(stage);
        int cols = (int) stage.size(1);
        double[] maxima = new double[(int) stage.size(0)];
        for (int i = 0; i < values.length; i++) maxima[i / cols] = Math.max(maxima[i / cols], values[i]);
        return maxima;
    }

    /** {@code total} ([rows, cols]) with each element raised to its row's / its column's stage maximum. */
    private static INDArray raisedTo(INDArray total, double[] perRow, double[] perColumn) {
        double[] values = flat(total);
        int cols = (int) total.size(1);
        for (int i = 0; i < values.length; i++) {
            if (perRow != null) values[i] = Math.max(values[i], perRow[i / cols]);
            if (perColumn != null) values[i] = Math.max(values[i], perColumn[i % cols]);
        }
        return Nd4j.createFromArray(values).reshape(total.shape());
    }

    /** The scalar multiply's own result is a stage too: |scaling| above 1 widens it. */
    private static double scaleMagnitude(double scaling) {
        return Math.max(1.0, Math.abs(scaling));
    }

    /**
     * lora_matmul: stages are the base GEMM, {@code temp1 = input @ loraA^T} (any entry of an
     * input row overflowing contaminates that whole output row), {@code L = temp1 @ loraB^T} and
     * the final add of base and the scaled L.
     */
    public static INDArray loraMatmulFiniteMagnitude(INDArray input, INDArray weight, INDArray loraA,
                                                     INDArray loraB, double scaling, boolean transposeWeight) {
        INDArray in = MatmulContractionBound.finiteAbs(input);
        INDArray base = Nd4j.matmul(in, MatmulContractionBound.finiteAbs(weight), false, transposeWeight, false);
        INDArray temp1 = Nd4j.matmul(in, MatmulContractionBound.finiteAbs(loraA), false, true, false);
        INDArray lora = Nd4j.matmul(temp1, MatmulContractionBound.finiteAbs(loraB), false, true, false);
        return raisedTo(base.add(lora.mul(scaleMagnitude(scaling))), rowMaxima(temp1), null);
    }

    /**
     * loha_matmul: stages are prod1 = B1 @ A1 and prod2 = B2 @ A2 (both [N,K]), their Hadamard
     * product delta, the contribution {@code input @ delta^T} and the final add. Row n of any of
     * the three [N,K] stages overflowing contaminates output column n of every input row.
     */
    public static INDArray lohaMatmulFiniteMagnitude(INDArray input, INDArray weight, INDArray lohaA1,
                                                     INDArray lohaB1, INDArray lohaA2, INDArray lohaB2,
                                                     double scaling, boolean transposeWeight) {
        INDArray in = MatmulContractionBound.finiteAbs(input);
        LohaDelta magnitude = new LohaDelta(MatmulContractionBound.finiteAbs(lohaA1),
                MatmulContractionBound.finiteAbs(lohaB1), MatmulContractionBound.finiteAbs(lohaA2),
                MatmulContractionBound.finiteAbs(lohaB2), MatmulContractionBound.FLOAT_UNIT_ROUNDOFF);
        INDArray base = Nd4j.matmul(in, MatmulContractionBound.finiteAbs(weight), false, transposeWeight, false);
        INDArray contribution = Nd4j.matmul(in, magnitude.exactDelta, false, true, false);
        double[] prod1 = rowMaxima(magnitude.exactProd1);
        double[] prod2 = rowMaxima(magnitude.exactProd2);
        double[] delta = rowMaxima(magnitude.exactDelta);
        double[] stages = new double[delta.length];
        for (int n = 0; n < stages.length; n++) stages[n] = Math.max(Math.max(prod1[n], prod2[n]), delta[n]);
        return raisedTo(base.add(contribution.mul(scaleMagnitude(scaling))), null, stages);
    }

    /**
     * lokr_matmul (scaling 1.0, transposeWeight true: the only variant with a derived bound):
     * stages are {@code ba = B @ A}, the Kronecker delta, the contribution and the final add.
     * Delta row n = (f1Index * d1 + d1Index) holds C[f1Index, :] * ba[d1Index, :], so an
     * overflowing ba row contaminates every output column with that d1Index.
     */
    public static INDArray lokrMatmulFiniteMagnitude(INDArray input, INDArray weight, INDArray lokrC,
                                                     INDArray lokrA, INDArray lokrB) {
        INDArray in = MatmulContractionBound.finiteAbs(input);
        LokrDelta magnitude = new LokrDelta(MatmulContractionBound.finiteAbs(lokrC),
                MatmulContractionBound.finiteAbs(lokrA), MatmulContractionBound.finiteAbs(lokrB),
                MatmulContractionBound.FLOAT_UNIT_ROUNDOFF);
        INDArray base = Nd4j.matmul(in, MatmulContractionBound.finiteAbs(weight), false, true, false);
        INDArray contribution = Nd4j.matmul(in, magnitude.exactDelta, false, true, false);
        double[] ba = rowMaxima(magnitude.exactBa);
        double[] delta = rowMaxima(magnitude.exactDelta);
        double[] stages = new double[delta.length];
        for (int n = 0; n < stages.length; n++) stages[n] = Math.max(delta[n], ba[n % ba.length]);
        return raisedTo(base.add(contribution), null, stages);
    }

    // ======================================================================
    // 6. lokr_matmul_bp (lokr_matmul.cpp:160-313; scaling :186, transposeWeight :187,
    //    factor1/factor2 :189-190):
    //    dLdInput = dLdOut@weight + dLdOut@lokrDelta
    //    dLdWeight = dLdOut^T@input = dLdLokrDelta (same formula, transposeWeight branch)
    //    dLdKronecker = undo-permute(reshape(dLdLokrDelta))
    //    dLdBa = sum_{f1,f2}(dLdKronecker * lokrC); dLdLokrC = sum_{d1,d2}(dLdKronecker * ba)
    //    dLdLokrB = dLdBa@lokrA^T; dLdLokrA = lokrB^T@dLdBa
    // ======================================================================

    /**
     * lokr_matmul_bp: operands (input [B,K], weight [N,K], lokrC [f1,f2], lokrA [DIM,d2], lokrB
     * [d1,DIM], dLdOut [B,N]). Outputs: 0 dLdInput [B,K], 1 dLdWeight [N,K], 2 dLdLokrC [f1,f2],
     * 3 dLdLokrA [DIM,d2], 4 dLdLokrB [d1,DIM].
     *
     * <p>Only the {@code scaling == 1.0}, {@code transposeWeight == true} variant has a derived
     * bound; any other returns {@code null}.
     */
    public static INDArray[] lokrMatmulBackward(INDArray input, INDArray weight, INDArray lokrC, INDArray lokrA,
                                                INDArray lokrB, INDArray dLdOut, double scaling,
                                                boolean transposeWeight, double u) {
        if (scaling != 1.0 || !transposeWeight) return null;
        long f1 = lokrC.size(0), f2 = lokrC.size(1), d1 = lokrB.size(0), d2 = lokrA.size(1);
        LokrDelta delta = new LokrDelta(lokrC, lokrA, lokrB, u);
        INDArray dLdOutD = exact(dLdOut), inputD = exact(input);

        INDArray dInputBase = MatmulContractionBound.bound(dLdOut, weight, false, false, false, 1.0, u);
        INDArray dInputPropagated = Nd4j.matmul(abs(dLdOutD), delta.deltaBound, false, false, false);
        INDArray dInputFinal = MatmulContractionBound.bound(dLdOut, delta.exactDelta, false, false, false, 1.0, u);
        INDArray dInputBound = dInputBase.add(dInputPropagated).add(dInputFinal);

        INDArray exactDLdLokrDelta = Nd4j.matmul(dLdOutD, inputD, true, false, false);
        INDArray dLdLokrDeltaBound = MatmulContractionBound.bound(dLdOut, input, true, false, false, 1.0, u);
        INDArray dWeightBound = dLdLokrDeltaBound;

        INDArray exactDLdKronecker = exactDLdLokrDelta.reshape('c', f1, d1, f2, d2)
                .permute(0, 2, 1, 3).dup('c');
        INDArray dLdKroneckerBound = dLdLokrDeltaBound.reshape('c', f1, d1, f2, d2)
                .permute(0, 2, 1, 3).dup('c');

        INDArray cReshapedAbs = abs(exact(lokrC)).reshape('c', f1, f2, 1, 1);
        INDArray cReshapedExact = exact(lokrC).reshape('c', f1, f2, 1, 1);
        INDArray baReshapedAbs = abs(delta.exactBa).reshape('c', 1, 1, d1, d2);
        INDArray baReshapedBound = delta.baBound.reshape('c', 1, 1, d1, d2);

        // lokrC is a raw input (no uncertainty of its own), so dL/d(ba) = sum_{f1,f2}(dLdKronecker *
        // lokrC) only inherits dLdKronecker's own uncertainty, scaled by |lokrC|.
        INDArray exactDLdBaFull = exactDLdKronecker.mul(cReshapedExact);
        INDArray dLdBaFullBound = dLdKroneckerBound.mul(cReshapedAbs);
        INDArray exactDLdBa = exactDLdBaFull.sum(true, 0, 1).reshape('c', d1, d2);
        INDArray dLdBaBound = dLdBaFullBound.sum(false, 0, 1).reshape('c', d1, d2);

        // ba DOES carry its own uncertainty (baBound, from lokrB@lokrA), so dL/d(lokrC) = sum_{d1,d2}
        // (dLdKronecker * ba) is a Hadamard of two uncertain quantities -- the product rule again.
        // Only the bound is needed here (dLdLokrC is a final output, not an upstream GEMM operand).
        INDArray dLdLokrCFullBound = abs(exactDLdKronecker).mul(baReshapedBound)
                .add(baReshapedAbs.mul(dLdKroneckerBound));
        INDArray dLdLokrCBound = dLdLokrCFullBound.sum(false, 2, 3).reshape('c', f1, f2);

        INDArray dLokrBPropagated = Nd4j.matmul(dLdBaBound, abs(exact(lokrA)), false, true, false);
        INDArray dLokrBFinal = MatmulContractionBound.bound(exactDLdBa, lokrA, false, true, false, 1.0, u);
        INDArray dLokrBBound = dLokrBPropagated.add(dLokrBFinal);

        INDArray dLokrAPropagated = Nd4j.matmul(abs(exact(lokrB)), dLdBaBound, true, false, false);
        INDArray dLokrAFinal = MatmulContractionBound.bound(lokrB, exactDLdBa, true, false, false, 1.0, u);
        INDArray dLokrABound = dLokrAPropagated.add(dLokrAFinal);

        return new INDArray[]{dInputBound, dWeightBound, dLdLokrCBound, dLokrABound, dLokrBBound};
    }

    // ======================================================================
    // 7. dora_matmul -- output = input@finalWeight^T, finalWeight = direction*magnitude,
    //    direction = wEff/norm, norm = sqrt(sum_k(wEff^2) + eps), wEff = weight + scaling*(B@A)
    //    (dora_matmul.cpp:38-128; scaling = T_ARG(0) default 1.0 :51, eps = T_ARG(2) default
    //    1e-8 :52; first-order error propagation through the normalize chain)
    // ======================================================================

    /** The whole forward normalize chain, computed exactly (DOUBLE) and with a first-order
     *  propagated bound at every step: add (triangle ineq.), square/sqrt/divide (derivative),
     *  row-sum reduction (sum of non-negative per-element bounds). */
    private static final class DoraChain {
        final INDArray exactDirection, exactNorm, exactFinalWeight, directionBound, finalWeightBound, wEffBound,
                normBound;

        DoraChain(INDArray weight, INDArray loraA, INDArray loraB, INDArray magnitude, double eps, double u) {
            INDArray weightD = exact(weight), loraAD = exact(loraA), loraBD = exact(loraB);
            INDArray magD = exact(magnitude).reshape('c', weight.size(0), 1);
            INDArray loraDeltaBound = MatmulContractionBound.bound(loraB, loraA, false, false, false, 1.0, u);
            INDArray exactLoraDelta = Nd4j.matmul(loraBD, loraAD, false, false, false);
            INDArray exactWEff = weightD.add(exactLoraDelta);
            wEffBound = loraDeltaBound;
            INDArray exactWEffSquared = exactWEff.mul(exactWEff);
            INDArray wEffSquaredBound = abs(exactWEff).mul(wEffBound).mul(2.0);
            INDArray exactNormSquared = exactWEffSquared.sum(true, 1).add(eps);
            INDArray normSquaredBound = wEffSquaredBound.sum(false, 1).reshape('c', weight.size(0), 1);
            exactNorm = Transforms.sqrt(exactNormSquared, true);
            normBound = normSquaredBound.div(exactNorm.mul(2.0));
            exactDirection = exactWEff.dup().divColumnVector(exactNorm);
            directionBound = wEffBound.add(abs(exactDirection).mulColumnVector(normBound)).divColumnVector(exactNorm);
            exactFinalWeight = exactDirection.mulColumnVector(magD);
            finalWeightBound = directionBound.mulColumnVector(abs(magD));
        }
    }

    /**
     * dora_matmul: operands (input [B,K], weight [N,K], loraA [R,K], loraB [N,R], magnitude [N] or
     * [N,1]). Output 0: {@code [B,N]}.
     *
     * <p>The derived chain has no scaling term (wEff = weight + B@A), so only {@code scaling ==
     * 1.0} has a derived bound; any other returns {@code null}.
     */
    public static INDArray[] doraMatmul(INDArray input, INDArray weight, INDArray loraA, INDArray loraB,
                                        INDArray magnitude, double scaling, double eps, double u) {
        if (scaling != 1.0) return null;
        DoraChain chain = new DoraChain(weight, loraA, loraB, magnitude, eps, u);
        INDArray propagated = Nd4j.matmul(abs(exact(input)), chain.finalWeightBound, false, true, false);
        INDArray finalGemmBound = MatmulContractionBound.bound(input, chain.exactFinalWeight, false, true, false,
                1.0, u);
        return new INDArray[]{propagated.add(finalGemmBound)};
    }

    // ======================================================================
    // 8. dora_matmul_bp (dora_matmul.cpp:149-270; scaling :173, eps :174):
    //    dLdInput = dLdOut@finalWeight
    //    dLdOutTimesInput(doti) = dLdOut^T@input
    //    gradMagTemp = doti ⊙ direction; dLdMagnitude = sum_k(gradMagTemp)
    //    tangent = doti - direction*sum_k(gradMagTemp); gradDirection = (tangent*magnitude)/norm
    //    dLdWeight = gradDirection
    //    dLdLoraA = loraB^T@gradDirection; dLdLoraB = gradDirection@loraA^T
    // ======================================================================

    /**
     * dora_matmul_bp: operands (input [B,K], weight [N,K], loraA [R,K], loraB [N,R], magnitude [N]
     * or [N,1], dLdOut [B,N]). Outputs: 0 dLdInput [B,K], 1 dLdWeight [N,K], 2 dLdLoraA [R,K],
     * 3 dLdLoraB [N,R], 4 dLdMagnitude (the bound is shaped {@code [N]}; the output is magnitude's
     * own shape, the same N elements).
     *
     * <p>Only {@code scaling == 1.0} has a derived bound (see {@link #doraMatmul}); any other
     * returns {@code null}.
     */
    public static INDArray[] doraMatmulBackward(INDArray input, INDArray weight, INDArray loraA, INDArray loraB,
                                                INDArray magnitude, INDArray dLdOut, double scaling, double eps,
                                                double u) {
        if (scaling != 1.0) return null;
        DoraChain chain = new DoraChain(weight, loraA, loraB, magnitude, eps, u);
        INDArray dLdOutD = exact(dLdOut), inputD = exact(input);

        INDArray dInputPropagated = Nd4j.matmul(abs(dLdOutD), chain.finalWeightBound, false, false, false);
        INDArray dInputFinal = MatmulContractionBound.bound(dLdOut, chain.exactFinalWeight, false, false, false,
                1.0, u);
        INDArray dInputBound = dInputPropagated.add(dInputFinal);

        INDArray exactDoti = Nd4j.matmul(dLdOutD, inputD, true, false, false);
        INDArray dotiBound = MatmulContractionBound.bound(dLdOut, input, true, false, false, 1.0, u);

        INDArray exactGradMagTemp = exactDoti.mul(chain.exactDirection);
        INDArray gradMagTempBound = abs(exactDoti).mul(chain.directionBound)
                .add(abs(chain.exactDirection).mul(dotiBound));
        INDArray exactGradMagKeep = exactGradMagTemp.sum(true, 1);
        INDArray gradMagKeepBound = gradMagTempBound.sum(true, 1);

        INDArray exactProjection = chain.exactDirection.dup().mulColumnVector(exactGradMagKeep);
        INDArray projectionBound = abs(chain.exactDirection).mulColumnVector(gradMagKeepBound)
                .add(chain.directionBound.mulColumnVector(abs(exactGradMagKeep)));
        INDArray exactTangent = exactDoti.sub(exactProjection);
        INDArray tangentBound = dotiBound.add(projectionBound);

        INDArray magD = exact(magnitude).reshape('c', weight.size(0), 1);
        INDArray exactGradDirectionTemp = exactTangent.mulColumnVector(magD);
        INDArray gradDirectionTempBound = tangentBound.mulColumnVector(abs(magD));
        INDArray exactGradDirection = exactGradDirectionTemp.dup().divColumnVector(chain.exactNorm);
        INDArray gradDirectionBound = gradDirectionTempBound
                .add(abs(exactGradDirection).mulColumnVector(chain.normBound)).divColumnVector(chain.exactNorm);

        INDArray dWeightBound = gradDirectionBound;

        INDArray dLoraAPropagated = Nd4j.matmul(abs(exact(loraB)), gradDirectionBound, true, false, false);
        INDArray dLoraAFinal = MatmulContractionBound.bound(loraB, exactGradDirection, true, false, false, 1.0, u);
        INDArray dLoraABound = dLoraAPropagated.add(dLoraAFinal);

        INDArray dLoraBPropagated = Nd4j.matmul(gradDirectionBound, abs(exact(loraA)), false, true, false);
        INDArray dLoraBFinal = MatmulContractionBound.bound(exactGradDirection, loraA, false, true, false, 1.0, u);
        INDArray dLoraBBound = dLoraBPropagated.add(dLoraBFinal);

        INDArray dMagnitudeBound = gradMagTempBound.sum(false, 1);

        return new INDArray[]{dInputBound, dWeightBound, dLoraABound, dLoraBBound, dMagnitudeBound};
    }

    // ======================================================================
    // 9. multi_lora_matmul -- single adapter (numAdapters=1, batch=1) reduces to lora_matmul's
    //    own formula with an UNtransposed [in,out] base weight and UNtransposed loraA[in,r]/
    //    loraB[r,out] (multi_lora_matmul.cpp:41-110): output = input@baseWeight + (input@loraA)@loraB.
    //    alpha = T_ARG_OR(0, 1.0) (multi_lora_matmul.cpp:58 forward, :231 backward).
    //    Only this reduction has a derived bound: a row whose adapter id is out of range is
    //    skipped by native (output = the base term alone), and rows sharing an adapter accumulate
    //    in the adapter gradients, neither of which is covered by the reviewed derivation.
    // ======================================================================

    /** True for the reduction the derivation covers: one row, one adapter, and that adapter's id. */
    private static boolean isSingleAdapterSingleRow(INDArray input, INDArray loraA, INDArray loraB,
                                                    INDArray adapterIds) {
        return input.rank() == 2 && loraA.rank() == 3 && loraB.rank() == 3
                && input.size(0) == 1 && loraA.size(0) == 1 && loraB.size(0) == 1
                && adapterIds.length() == 1 && adapterIds.getLong(0) == 0;
    }

    /**
     * multi_lora_matmul: operands (input [1,K], baseWeight [K,N], loraA [1,K,R], loraB [1,R,N],
     * adapterIds [1]). Output 0: {@code [1,N]}. Returns {@code null} unless the operands are the
     * single-adapter, single-row reduction with adapter id 0 and {@code alpha == 1.0}.
     */
    public static INDArray[] multiLoraMatmul(INDArray input, INDArray baseWeight, INDArray loraA, INDArray loraB,
                                             INDArray adapterIds, double alpha, double u) {
        if (alpha != 1.0 || !isSingleAdapterSingleRow(input, loraA, loraB, adapterIds)) return null;
        INDArray loraA2d = loraA.reshape('c', loraA.size(1), loraA.size(2));
        INDArray loraB2d = loraB.reshape('c', loraB.size(1), loraB.size(2));
        INDArray inputD = exact(input), loraAD = exact(loraA2d), loraBD = exact(loraB2d);
        INDArray baseBound = MatmulContractionBound.bound(input, baseWeight, false, false, false, 1.0, u);
        INDArray tempBound = MatmulContractionBound.bound(input, loraA2d, false, false, false, 1.0, u);
        INDArray exactTemp = Nd4j.matmul(inputD, loraAD, false, false, false);
        INDArray propagated = Nd4j.matmul(tempBound, abs(loraBD), false, false, false);
        INDArray finalGemmBound = MatmulContractionBound.bound(exactTemp, loraB2d, false, false, false, 1.0, u);
        return new INDArray[]{baseBound.add(propagated).add(finalGemmBound)};
    }

    // ======================================================================
    // 10. multi_lora_matmul_bp -- single adapter, mirrors multi_lora_matmul's own UNtransposed
    //     layout: dX = gradOut@baseWeight^T + (gradOut@loraB^T)@loraA^T,
    //     dLoraA = input^T@temp, dLoraB = temp1^T@gradOut, temp=gradOut@loraB^T,
    //     temp1=input@loraA (multi_lora_matmul.cpp:172-...)
    // ======================================================================

    /**
     * multi_lora_matmul_bp: operands (input [1,K], baseWeight [K,N], loraA [1,K,R], loraB [1,R,N],
     * adapterIds [1], gradOut [1,N]). Outputs: 0 dX [1,K], 1 dLoraA [1,K,R], 2 dLoraB [1,R,N].
     * Returns {@code null} unless the operands are the single-adapter, single-row reduction with
     * adapter id 0 and {@code alpha == 1.0}.
     *
     * <p>dX's base term mirrors {@code lora_matmul_bp}'s own dLdInput base term with baseWeight
     * UNtransposed (gradOut@baseWeight^T, since baseWeight here is [in,out] not [out,in]); its
     * LoRA term and dLoraA/dLoraB mirror {@code lora_matmul_bp}'s own temp/dLdLoraA/dLdLoraB
     * chain with loraA/loraB UNtransposed throughout, exactly as multi_lora_matmul's own forward
     * reads them untransposed (see {@link #multiLoraMatmul}).
     */
    public static INDArray[] multiLoraMatmulBackward(INDArray input, INDArray baseWeight, INDArray loraA,
                                                     INDArray loraB, INDArray adapterIds, INDArray gradOut,
                                                     double alpha, double u) {
        if (alpha != 1.0 || !isSingleAdapterSingleRow(input, loraA, loraB, adapterIds)) return null;
        INDArray loraA2d = loraA.reshape('c', loraA.size(1), loraA.size(2));
        INDArray loraB2d = loraB.reshape('c', loraB.size(1), loraB.size(2));
        INDArray gradOutD = exact(gradOut), inputD = exact(input), loraAD = exact(loraA2d), loraBD = exact(loraB2d);

        INDArray tempBound = MatmulContractionBound.bound(gradOut, loraB2d, false, true, false, 1.0, u);
        INDArray exactTemp = Nd4j.matmul(gradOutD, loraBD, false, true, false);

        INDArray dXBase = MatmulContractionBound.bound(gradOut, baseWeight, false, true, false, 1.0, u);
        INDArray dXPropagated = Nd4j.matmul(tempBound, abs(loraAD), false, true, false);
        INDArray dXFinal = MatmulContractionBound.bound(exactTemp, loraA2d, false, true, false, 1.0, u);
        INDArray dXBound = dXBase.add(dXPropagated).add(dXFinal);

        long k = loraA2d.size(0), r = loraA2d.size(1), n = loraB2d.size(1);
        INDArray dLoraAPropagated = Nd4j.matmul(abs(inputD), tempBound, true, false, false);
        INDArray dLoraAFinal = MatmulContractionBound.bound(input, exactTemp, true, false, false, 1.0, u);
        INDArray dLoraABound = dLoraAPropagated.add(dLoraAFinal).reshape('c', 1, k, r);

        INDArray temp1Bound = MatmulContractionBound.bound(input, loraA2d, false, false, false, 1.0, u);
        INDArray exactTemp1 = Nd4j.matmul(inputD, loraAD, false, false, false);
        INDArray dLoraBPropagated = Nd4j.matmul(temp1Bound, abs(gradOutD), true, false, false);
        INDArray dLoraBFinal = MatmulContractionBound.bound(exactTemp1, gradOut, true, false, false, 1.0, u);
        INDArray dLoraBBound = dLoraBPropagated.add(dLoraBFinal).reshape('c', 1, r, n);

        return new INDArray[]{dXBound, dLoraABound, dLoraBBound};
    }
}
