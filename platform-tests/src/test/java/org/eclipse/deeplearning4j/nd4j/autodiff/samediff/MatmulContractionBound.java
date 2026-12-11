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

import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogComparison.ElementParity;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.contract.KernelSpecContract;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.util.function.IntFunction;
import java.util.function.IntToDoubleFunction;

import static org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogComparison.specialValueParity;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.fail;

/**
 * The single place a test states ADR-0141's parity contract for a CONTRACT (MATMUL) row. A lane
 * that compiles the K-contraction (a vendor GEMM, a tiled dot) is not held to raw-bit equality
 * with native: two valid summation orders of the same K products, with or without FMA, differ by
 * at most {@code 2 gamma_K sum_k |x_k y_k|}, {@code gamma_K = K u / (1 - K u)}. The alpha
 * product, every separately rounded addend (a bias, {@code beta * zPrior}) and the store round
 * once more on each side, at most {@code u} of a value no larger than
 * {@code |alpha| sum_k |x_k y_k| + sum |addend|}. So per element:
 *
 * <pre>
 *   |native - lane| &lt;= 2 gamma_K |alpha| sum|x||y| + 4u (|alpha| sum|x||y| + sum|addend|) + MIN_NORMAL
 * </pre>
 *
 * <p>The bound has no slack for a wrong term: a stale {@code beta * z} read, a dropped bias or a
 * misplaced transpose is the size of an output value, orders of magnitude past it. NaN and
 * infinity have no tolerance at all -- {@link #assertWithin} requires both sides to agree on them
 * exactly.
 *
 * <p><b>This envelope is the CEILING</b> (ADR-0184 decision 5, as amended): it is the worst case of ANY two
 * summation orders. Comparisons are bit-exact when both folds are the framework's own ({@link ContractionUlp#oweBits});
 * otherwise a comparison is held to this envelope at the call's own K, {@code (2*gamma_K + 4u)*M}, and no per-engine
 * contraction ULP figure exists. The {@link #bound}, {@link #tolerance(INDArray, INDArray, boolean, boolean, boolean,
 * double, double, INDArray...)} and {@link #toleranceFromMagnitude(INDArray, INDArray, long, double, INDArray...)}
 * overloads state that envelope; the chained composites below compose their bound from the envelope's own derivation.
 */
public final class MatmulContractionBound {

    /** FLOAT32 unit roundoff, 2^-24 -- every f-dtype CONTRACT accumulates in FLOAT32 or wider. */
    public static final double FLOAT_UNIT_ROUNDOFF = 0x1p-24;
    private static final int REPORTED_MISMATCHES = 8;
    /** The roundings of an addend and of the result's store, in units of u, summed over both sides of a comparison. */
    private static final double ADDEND_ROUNDINGS = 4.0;

    private MatmulContractionBound() {
    }

    /**
     * The unit roundoff of a CONTRACT result stored as {@code dtype}: the storage lattice's own ({@link
     * TranscendentalUlp#unitRoundoff}) for every floating dtype, FLOAT8 and FLOAT8_E5M2 included; {@link
     * #FLOAT_UNIT_ROUNDOFF} for a non-floating result, as before.
     */
    public static double unitRoundoff(DataType dtype) {
        return TranscendentalUlp.isLatticeType(dtype) ? TranscendentalUlp.unitRoundoff(dtype) : FLOAT_UNIT_ROUNDOFF;
    }

    /**
     * {@code lane}'s declared deviation of its own {@code exp} from native's for {@code row}, in ULP of
     * {@code dtype} (TranscendentalUlpBounds.h, read from the native catalog inventory like every other parity
     * comparison): {@code 0} when the lane declares none -- its {@code exp} is native's. The
     * {@code vendorExpUlp} argument of {@link #attentionBound}.
     */
    public static double vendorExpUlp(LaneUnderTest lane, String row, DataType dtype) {
        // No lane: native compared with native (NativeDeclarableDtypeSweepTest's graph path against its eager run),
        // so both sides' exp is native's own.
        if (lane == null) return 0.0;
        final String inventory = Nd4j.getNativeOps().kernelSpecCatalogInventoryReport();
        if (inventory == null || inventory.isEmpty() || inventory.startsWith("CATALOG_INVENTORY_ERROR")) {
            fail("kernelSpecCatalogInventoryReport() returned nothing usable: " + inventory);
        }
        // The inventory's lines are keyed by the row's registered name; a caller may hold an alias.
        final KernelSpecContract contract = KernelSpecContract.contract(row);
        final TranscendentalUlp.RowBound share = TranscendentalUlp.rowBound(
                contract == null ? row : contract.getName(), lane.coverageEngineName, dtype, inventory);
        return share == null ? 0.0 : share.ulp;
    }

    /** {@link #bound(INDArray, INDArray, boolean, boolean, boolean, double, double, INDArray...)}
     *  for an untransposed FLOAT32 contraction. */
    public static INDArray bound(INDArray x, INDArray y, double alpha, INDArray... addends) {
        return bound(x, y, false, false, false, alpha, FLOAT_UNIT_ROUNDOFF, addends);
    }

    /**
     * The per-element bound, shaped like {@code matmul(x, y)} under the given transposes (rank-1,
     * rank-2 and batched operands, as the matmul op itself takes them), as DOUBLE.
     *
     * @param unitRoundoff the unit roundoff the comparison is held to
     * @param addends      each elementwise term the epilogue adds with its own rounding, shaped
     *                     like the result (a bias, {@code beta * zPrior}); their magnitudes widen
     *                     the rounding term, never gamma_K
     */
    public static INDArray bound(INDArray x, INDArray y, boolean transposeX, boolean transposeY,
                                 boolean transposeResult, double alpha, double unitRoundoff, INDArray... addends) {
        long k = contractionLength(x, transposeX);
        INDArray magnitude = magnitude(x, y, transposeX, transposeY, transposeResult, alpha);
        return boundFromMagnitude(magnitude, k, unitRoundoff, addends);
    }

    /**
     * The per-element bound of {@code alpha * matmul(x, y) + beta * C} when a VENDOR GEMM computes the
     * {@code beta * C} term itself (ruling (a): CUDA native passes beta straight into cuBLAS, MmulHelper.cu's
     * {@code cublasGemmEx} / {@code cublasLtMatmul}). cuBLAS documents no rounding for its epilogue: a split-K
     * reduction, or a destination seeded with {@code beta * C} before the partial products land, folds that term
     * into the K accumulation as one more summand. {@link #bound}'s addends are charged only the rounding share
     * {@code 4u |addend|}, never gamma_K, which holds for a separately rounded addend (CPU native's
     * {@code R(R(alpha acc) + R(beta C))} under {@code -ffp-contract=off}) and not for a folded one. Here the term
     * joins the fold: the magnitude is {@code M + |beta * C|} over {@code K + 1} terms, so
     * <pre>
     *   |native - lane| &lt;= 2 gamma_{K+1} (M + |beta C|) + 4u (M + |beta C| + sum|addend|) + MIN_NORMAL
     * </pre>
     * Each side still rounds the alpha product, the {@code beta * C} product and the store at most once
     * (at most {@code 2u} of {@code M + |beta C|} per side), so the rounding share is unchanged. The bound has no
     * slack for a wrong term: a stale or dropped {@code beta * C} is the size of an output value. Use it ONLY where
     * native's {@code beta * C} is vendor-computed; a cell whose {@code beta * C} both sides round separately keeps
     * {@link #bound} with the term as an addend, or bit-exactness where the folds owe each other their bits.
     *
     * @param betaPrior    {@code beta * C}, elementwise, shaped like the result (computed in DOUBLE from the stored
     *                     {@code C})
     * @param addends      every other elementwise term the epilogue adds with its own rounding (a bias)
     */
    public static INDArray boundWithVendorBetaTerm(INDArray x, INDArray y, boolean transposeX, boolean transposeY,
                                                   boolean transposeResult, double alpha, double unitRoundoff,
                                                   INDArray betaPrior, INDArray... addends) {
        long k = contractionLength(x, transposeX);
        INDArray magnitude = magnitude(x, y, transposeX, transposeY, transposeResult, alpha)
                .addi(Transforms.abs(betaPrior.castTo(DataType.DOUBLE), true));
        return boundFromMagnitude(magnitude, k + 1, unitRoundoff, addends);
    }

    /**
     * The {@link Tolerance} of {@link #boundWithVendorBetaTerm}: the finite-terms magnitude adds the finite
     * {@code |beta * C|}, since a folded term takes part in any reassociated partial sum that can overflow the
     * accumulator (ADR-0141's case (3)).
     */
    public static Tolerance toleranceWithVendorBetaTerm(INDArray x, INDArray y, boolean transposeX,
                                                        boolean transposeY, boolean transposeResult, double alpha,
                                                        double unitRoundoff, INDArray betaPrior,
                                                        INDArray... addends) {
        INDArray finiteMagnitude = Nd4j.matmul(finiteAbs(x), finiteAbs(y), transposeX, transposeY, transposeResult)
                .muli(Math.abs(alpha)).addi(finiteAbs(betaPrior));
        return new Tolerance(boundWithVendorBetaTerm(x, y, transposeX, transposeY, transposeResult, alpha,
                unitRoundoff, betaPrior, addends), finiteMagnitude, unitRoundoff);
    }

    /**
     * {@code M = |alpha| sum_k |x_k y_k|} of the contraction {@code alpha * matmul(x, y)} under the given
     * transposes, per output element, shaped like {@code matmul(x, y)}, as DOUBLE: the magnitude the worst-case
     * envelope ({@link #boundFromMagnitude}) is stated relative to.
     */
    public static INDArray magnitude(INDArray x, INDArray y, boolean transposeX, boolean transposeY,
                                     boolean transposeResult, double alpha) {
        INDArray absX = Transforms.abs(x.castTo(DataType.DOUBLE), true);
        INDArray absY = Transforms.abs(y.castTo(DataType.DOUBLE), true);
        return Nd4j.matmul(absX, absY, transposeX, transposeY, transposeResult).muli(Math.abs(alpha));
    }

    /** K, the number of products a contraction accumulates per output element: the contracted extent of
     *  {@code x} under {@code transposeX} (a rank-1 operand contracts its only extent). */
    public static long contractionLength(INDArray x, boolean transposeX) {
        return x.rank() == 1 ? x.size(0) : x.size(transposeX ? x.rank() - 2 : x.rank() - 1);
    }

    /** The accumulator type's own largest finite value: DOUBLE's for a DOUBLE CONTRACT, FLOAT32's
     *  for every narrower one -- HALF and BFLOAT16 accumulate in FLOAT32, the same convention
     *  {@link #boundFromMagnitude}'s {@code floor} already uses. */
    public static double accumulatorMax(double unitRoundoff) {
        return unitRoundoff < FLOAT_UNIT_ROUNDOFF ? Double.MAX_VALUE : (double) Float.MAX_VALUE;
    }

    /**
     * What a contraction's result is compared under: its per-element CONTRACT {@link #bound()} and
     * the magnitude its FINITE terms alone reach, from which {@link #overflowMask()} follows. The
     * two are built together ({@link #tolerance}, {@link #toleranceFromMagnitude}) so that every
     * comparison of a contraction applies ADR-0141's case (3); no caller restates or omits it.
     *
     * <p>Case (3) is the one relaxation of {@link #assertWithin}'s unconditional
     * NaN/Inf-exact-match rule. At an output element whose FINITE terms alone (every
     * {@code a_k * b_k} where neither factor is NaN or infinite) already sum, in magnitude and
     * scaled by {@code |alpha|}, past the accumulator's largest finite value, a reassociated
     * partial sum MAY itself round to {@code +-inf} before any literal non-finite operand enters
     * the picture. Once that is possible, {@code +inf}, {@code -inf}, {@code NaN} (an overflowing
     * partial colliding with an opposite-signed one) and a bounded finite value are ALL legitimate
     * readings of the same declared contraction, and the summation order alone decides which one
     * a lane lands on.
     *
     * <p>Every OTHER case is what the unconditional rule already enforces, unweakened: a NaN term
     * (a NaN operand, or an infinite operand times exactly zero) forces NaN on both sides in every
     * order; a literal {@code +-inf} operand term whose other (finite) terms cannot overflow forces
     * one specific signed infinity (same sign throughout) or NaN (both signs) on both sides; no
     * overflow risk at all is the ordinary finite bound. The mask is {@code false} for all three.
     */
    public static final class Tolerance {
        private final INDArray bound;
        private final INDArray finiteMagnitude;
        private final double unitRoundoff;

        private Tolerance(INDArray bound, INDArray finiteMagnitude, double unitRoundoff) {
            this.bound = bound;
            this.finiteMagnitude = finiteMagnitude;
            this.unitRoundoff = unitRoundoff;
        }

        /** The per-element bound, as DOUBLE, shaped like the contraction's result. */
        public INDArray bound() {
            return bound;
        }

        /** True at every element (in 'c' order) whose finite terms can overflow the accumulator. */
        public boolean[] overflowMask() {
            double accMax = accumulatorMax(unitRoundoff);
            double[] magnitude = finiteMagnitude.dup('c').data().asDouble();
            boolean[] mask = new boolean[magnitude.length];
            for (int i = 0; i < magnitude.length; i++) mask[i] = magnitude[i] > accMax;
            return mask;
        }

        /** The tolerance of the elementwise sum of this contraction's result and {@code other}'s:
         *  the bounds add, and so do the finite magnitudes the sum can reach. */
        public Tolerance plus(Tolerance other) {
            return new Tolerance(bound.add(other.bound), finiteMagnitude.add(other.finiteMagnitude), unitRoundoff);
        }
    }

    /** {@code |arr|} as DOUBLE with every NaN and infinite element replaced by 0: an operand of a
     *  FINITE-terms-only magnitude ({@link Tolerance}). */
    public static INDArray finiteAbs(INDArray arr) {
        // An empty operand (a K = 0 contraction, e.g. [2, 0] @ [0, 3]) holds no element to replace
        // and no buffer to read; its magnitude is the same empty shape, as bound() takes it.
        if (arr.isEmpty()) return arr.castTo(DataType.DOUBLE);
        double[] values = arr.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        for (int i = 0; i < values.length; i++) values[i] = Double.isFinite(values[i]) ? Math.abs(values[i]) : 0.0;
        return Nd4j.createFromArray(values).reshape(arr.shape());
    }

    /**
     * The {@link Tolerance} of {@code alpha * matmul(x, y)} under the given transposes, for every
     * rank and transpose combination {@link #bound(INDArray, INDArray, boolean, boolean, boolean,
     * double, double, INDArray...)} itself takes: the finite-terms magnitude is the same
     * contraction over {@link #finiteAbs} operands.
     */
    public static Tolerance tolerance(INDArray x, INDArray y, boolean transposeX, boolean transposeY,
                                      boolean transposeResult, double alpha, double unitRoundoff,
                                      INDArray... addends) {
        INDArray finiteMagnitude = Nd4j.matmul(finiteAbs(x), finiteAbs(y), transposeX, transposeY, transposeResult)
                .muli(Math.abs(alpha));
        return new Tolerance(bound(x, y, transposeX, transposeY, transposeResult, alpha, unitRoundoff, addends),
                finiteMagnitude, unitRoundoff);
    }

    /**
     * The {@link Tolerance} of a contraction that is not one matmul call ({@link
     * #boundFromMagnitude}): {@code finiteMagnitude} is {@code magnitude} recomputed over {@link
     * #finiteAbs} operands, shaped like it.
     */
    public static Tolerance toleranceFromMagnitude(INDArray magnitude, INDArray finiteMagnitude, long k,
                                                   double unitRoundoff, INDArray... addends) {
        return new Tolerance(boundFromMagnitude(magnitude, k, unitRoundoff, addends),
                finiteMagnitude.castTo(DataType.DOUBLE), unitRoundoff);
    }

    /**
     * The {@link Tolerance} of a result whose per-element {@code bound} the caller has already
     * derived (a chained composite: PeftMatmulBound's lora/loha/lokr rows propagate each GEMM's
     * bound through every stage after it), paired with {@code finiteMagnitude}: the largest
     * magnitude FINITE terms alone reach in ANY accumulation feeding that element, intermediate
     * stages included, because a stage that overflows the accumulator contaminates every later
     * stage that reads it whatever the last stage's own magnitude is. ADR-0141's case (3) then
     * applies wherever {@code finiteMagnitude} exceeds {@link #accumulatorMax}.
     */
    public static Tolerance toleranceOf(INDArray bound, INDArray finiteMagnitude, double unitRoundoff) {
        return new Tolerance(bound.castTo(DataType.DOUBLE), finiteMagnitude.castTo(DataType.DOUBLE), unitRoundoff);
    }

    /**
     * The same per-element bound for a contraction that is not one matmul call (a convolution's
     * im2col GEMM, chained depthwise/pointwise GEMMs): {@code magnitude} is
     * {@code |alpha| sum|x||y|} per element, shaped like the result, and {@code k} bounds the
     * products any element accumulates. gamma_K grows with K, so an upper bound stays sound.
     */
    public static INDArray boundFromMagnitude(INDArray magnitude, long k, double unitRoundoff, INDArray... addends) {
        magnitude = magnitude.castTo(DataType.DOUBLE).dup();
        // gamma_K is the accumulator's: DOUBLE's for a DOUBLE contraction, FLOAT32's for every
        // narrower one (HALF and BFLOAT16 accumulate in FLOAT32, as accumulatorMax and the floor
        // below assume). The storage roundoff only enters through the final rounding term.
        double accumulatorRoundoff = Math.min(unitRoundoff, FLOAT_UNIT_ROUNDOFF);
        if (k * accumulatorRoundoff >= 1.0)
            throw new IllegalArgumentException("gamma_K is undefined for k=" + k + " at unit roundoff " + accumulatorRoundoff);
        double gamma = k * accumulatorRoundoff / (1.0 - k * accumulatorRoundoff);
        INDArray values = magnitude.dup();
        for (INDArray addend : addends) values.addi(Transforms.abs(addend.castTo(DataType.DOUBLE), true));
        // The floor is one flushed subnormal of the accumulator: DOUBLE's for a DOUBLE contraction,
        // FLOAT32's for every narrower one (HALF and BFLOAT16 accumulate in FLOAT32).
        double floor = unitRoundoff < FLOAT_UNIT_ROUNDOFF ? Double.MIN_NORMAL : Float.MIN_NORMAL;
        return magnitude.muli(2.0 * gamma).addi(values.muli(ADDEND_ROUNDINGS * unitRoundoff)).addi(floor);
    }

    /**
     * The per-element bound for a {@code FUSED_GEMM_SWIGLU} CONTRACT row (fused_gemm_swiglu,
     * llm_ops.cpp; its KernelSpec program ContractTemplates.cpp's swigluProjectionEquation):
     * {@code out = R(R(g * R(sigmoid(g))) * v)} with {@code g = R(x * wGate)}, {@code v = R(x * wUp)},
     * every {@code R} a round to the output's storage. Both sides evaluate that same expression and
     * differ only in the two contractions' summation order and in their sigmoid evaluations. With
     * {@code Mg = sum|x||wGate|}, {@code Mv = sum|x||wUp|} and {@code c = (1 + gamma_K)(1 + u)}:
     * <ul>
     *   <li>each side's accumulated gate is within {@code gamma_K Mg} of the exact one and is then
     *       rounded once, so {@code |g_native - g_lane| <= dG = (2 gamma_K + 2u(1 + gamma_K)) Mg};
     *       likewise {@code dV} for the up projection;</li>
     *   <li>{@code |silu'| <= 1.1} and {@code |silu(g)| <= |g| <= c Mg}, so the exact tail
     *       {@code silu(g) v} moves by at most {@code 1.1 dG c Mv + c Mg dV};</li>
     *   <li>each side's tail carries a sigmoid evaluation error of at most {@code 4u} and three
     *       storage rounds of at most {@code u} each, a relative error of at most {@code 7.1u} of
     *       {@code |silu(g) v| <= c^2 Mg Mv}, once per side;</li>
     *   <li>a lane whose sigmoid evaluates {@code exp} with its own library declares how far that sits from
     *       native's ({@code vendorExpUlp}, TranscendentalUlpBounds.h; {@code 0} when its {@code exp} is native's):
     *       {@code exp(-g)} moves by a relative {@code 2u vendorExpUlp} at most, which moves
     *       {@code sigmoid = 1 / (1 + exp(-g))} by no more, so the lane's tail gains {@code 2u vendorExpUlp c^2 Mg Mv}
     *       (the {@link #attentionBound} precedent).</li>
     * </ul>
     * A wrong term -- a dropped gate, swapped weights, a missing sigmoid -- is the size of an output
     * value, past this bound by orders of magnitude at every float width.
     *
     * @param x            operand 0, {@code [..., K]}
     * @param wGate        operand 1, {@code [K, N]}
     * @param wUp          operand 2, {@code [K, N]}
     * @param unitRoundoff the output storage's unit roundoff ({@link #unitRoundoff(DataType)})
     * @param vendorExpUlp the lane's declared {@code exp} deviation from native, in ULP of the output dtype
     *                     ({@link #vendorExpUlp}; {@code 0} for a lane whose {@code exp} is native's)
     * @param addends      each elementwise term an epilogue adds to the result with its own rounding, shaped like
     *                     it; each widens the bound by {@code 4u |addend|}, as {@link #boundFromMagnitude} does
     * @return the bound, shaped {@code [prod(leading dims of x), N]}, as DOUBLE
     */
    public static INDArray swigluBound(INDArray x, INDArray wGate, INDArray wUp, double unitRoundoff,
                                       double vendorExpUlp, INDArray... addends) {
        long k = x.size(x.rank() - 1);
        INDArray absX = Transforms.abs(x.castTo(DataType.DOUBLE), true).reshape('c', x.length() / k, k);
        INDArray gateMagnitude = Nd4j.matmul(absX, Transforms.abs(wGate.castTo(DataType.DOUBLE), true));
        INDArray upMagnitude = Nd4j.matmul(absX, Transforms.abs(wUp.castTo(DataType.DOUBLE), true));
        double u = unitRoundoff;
        double gamma = k * u / (1.0 - k * u);
        double c = (1.0 + gamma) * (1.0 + u);
        double contraction = 2.0 * gamma + 2.0 * u * (1.0 + gamma);
        // 1.1 dG c Mv + c Mg dV = (1.1 + 1) c contraction Mg Mv; the tail is 2 * 7.1u c^2 Mg Mv, plus the lane's
        // declared exp share 2u vendorExpUlp c^2 Mg Mv (0 for a lane whose exp is native's: the old value).
        double perProduct = 2.1 * c * contraction + 2.0 * 7.1 * u * c * c + 2.0 * u * vendorExpUlp * c * c;
        double floor = unitRoundoff < FLOAT_UNIT_ROUNDOFF ? Double.MIN_NORMAL : Float.MIN_NORMAL;
        INDArray bound = gateMagnitude.muli(upMagnitude).muli(perProduct).addi(floor);
        for (INDArray addend : addends) {
            bound.addi(Transforms.abs(addend.castTo(DataType.DOUBLE), true).reshape('c', bound.shape())
                    .muli(ADDEND_ROUNDINGS * unitRoundoff));
        }
        return bound;
    }

    /**
     * The per-output bounds of the {@code fused_gemm_swiglu_bp} composite (llm_ops.cpp:962-1048; its RowGraph,
     * RowGraph.cpp:3160-3226). With M = prod(leading dims of x) and inputs (x [M, K], wGate [K, N], wUp [K, N],
     * gradOut h [M, N]), native and the lane evaluate the same chain, one floating dtype throughout:
     * <pre>
     *   g = R(x wGate), v = R(x wUp)                                     (recomputed forward, K-term GEMMs)
     *   dUp = R(h g s), dGate = R(h v s T), s = sigmoid(g), T = 1 + g(1 - s)   (siluAndMulBackwardElement)
     *   dWGate = R(x^T dGate), dWUp = R(x^T dUp)                         (M-term GEMMs)
     *   dX = R(R(dGate wGate^T) + R(dUp wUp^T))                          (N-term GEMMs, one add)
     * </pre>
     * They differ only in summation order, their sigmoid evaluations and the lane's declared exp share. Per
     * [M, N] element, with Mg = |x||wGate|, Mv = |x||wUp|, H = |h|, c = (1 + gamma_K)(1 + u) and
     * delta = 2(gamma_K + u(1 + gamma_K)):
     * <ul>
     *   <li>|g_native - g_lane| &lt;= delta Mg and |v_native - v_lane| &lt;= delta Mv (each side within gamma_K of
     *       the exact product, then one store); |g|, |v| &lt;= c Mg, c Mv on either side;</li>
     *   <li>dUp = h silu(g) with |silu'| &lt;= 1.1, so propagation moves it by at most 1.1 H delta Mg; its own
     *       evaluation (sigmoid 4u, two products, the store) is 7u relative of |h g s| &lt;= H c Mg, once per side,
     *       7.1u with the second-order terms;</li>
     *   <li>dGate = h v silu'(g) with |silu''| &lt;= 0.5, so propagation moves it by at most
     *       H (1.1 delta Mv + 0.5 c Mv delta Mg). Its evaluation is not relative: 1 - s cancels as s nears 1, so
     *       the error is absolute in T. Carried through 1 - s, g(1 - s), 1 + g(1 - s) and s T it is at most
     *       u (1 + 7|g|) for s T, plus 4u |s T| &lt;= 4.4u for the sigmoid and 4.4u for the three products and
     *       the store, i.e. u (9.8 + 7|g|) |h v| per side, bounded here by u (11 + 8|g|) to absorb the
     *       second-order terms at BFLOAT16;</li>
     *   <li>a lane whose exp deviates by a relative 2u vendorExpUlp moves s by no more, and
     *       |d(s T)/ds| s &lt;= s (1 + |g|) &lt;= 1 + |g|, so dGate gains 2u vendorExpUlp H c Mv (1 + c Mg) and
     *       dUp gains 2u vendorExpUlp H c Mg.</li>
     * </ul>
     * Either side's |dGate| is at most 1.1 H c Mv plus that element's bound, and |dUp| at most H c Mg plus its
     * bound. Each gradient GEMM then carries its operand's bound through |x| or |w| (exact on both sides) and adds
     * its own {@link #boundFromMagnitude} envelope at its own contraction length (M for dW, N for dX) over those
     * magnitudes; dX's add rounds once per side, 2u of the two terms' magnitudes. A wrong term (a dropped
     * sigmoid, swapped gradients, a missing dX half) is the size of an output value, far past every bound here.
     *
     *
     * <p>Contraction allowance (INC-6a8e4357f777): {@code contractionOwesBits} is the caller's shared vendor-vs-own
     * classification for this cell (ContractionUlp's registrations). All five GEMMs run through MmulHelper on the row's
     * one dtype, so one answer covers them. When it is true, a GEMM over bit-identical inputs is raw-bit: the
     * recompute GEMMs read x and the weights unchanged, so g and v carry no gamma_K difference (delta = 0). The gradient
     * GEMMs read dGate/dUp, which differ whenever the derivative node does. The caller holds the whole cell raw-bit when
     * that node also owes native its bits. Otherwise each side rounds its own different inputs, and gamma_K of each side's
     * magnitude is that rounding, not an order allowance.
     *
     * @param contractionOwesBits the shared classification: native and the lane fold every K in one declared order
     * @param unitRoundoff the storage's unit roundoff ({@link #unitRoundoff(DataType)})
     * @param vendorExpUlp the lane's declared exp deviation from native in ULP of the dtype ({@link #vendorExpUlp})
     * @return {dX [M, K], dWGate [K, N], dWUp [K, N]}, as DOUBLE
     */
    public static INDArray[] swigluBackwardBounds(INDArray x, INDArray wGate, INDArray wUp, INDArray gradOut,
                                                  boolean contractionOwesBits, double unitRoundoff,
                                                  double vendorExpUlp) {
        long k = x.size(x.rank() - 1);
        long n = wGate.size(1);
        long m = x.length() / k;
        INDArray absX = Transforms.abs(x.castTo(DataType.DOUBLE), true).reshape('c', m, k);
        INDArray absGate = Transforms.abs(wGate.castTo(DataType.DOUBLE), true);
        INDArray absUp = Transforms.abs(wUp.castTo(DataType.DOUBLE), true);
        INDArray absGrad = Transforms.abs(gradOut.castTo(DataType.DOUBLE), true).reshape('c', m, n);
        INDArray mg = Nd4j.matmul(absX, absGate);
        INDArray mv = Nd4j.matmul(absX, absUp);
        double u = unitRoundoff;
        double gamma = k * u / (1.0 - k * u);
        double c = (1.0 + gamma) * (1.0 + u);
        // The recompute GEMMs read identical operands on both sides: owing bits, they agree exactly.
        double delta = contractionOwesBits ? 0.0 : 2.0 * (gamma + u * (1.0 + gamma));
        double exp = 2.0 * u * vendorExpUlp;
        double floor = unitRoundoff < FLOAT_UNIT_ROUNDOFF ? Double.MIN_NORMAL : Float.MIN_NORMAL;

        // dUp = h silu(g): H Mg (1.1 delta + 2 * 7.1u c + exp c).
        INDArray upBound = mg.mul(1.1 * delta + 2.0 * 7.1 * u * c + exp * c).muli(absGrad).addi(floor);
        // dGate = h v silu'(g): H Mv (1.1 delta + 2 * 11u c + exp c + Mg (0.5 delta c + 2 * 8u c^2 + exp c^2)).
        INDArray gateBound = mg.mul(0.5 * delta * c + 2.0 * 8.0 * u * c * c + exp * c * c)
                .addi(1.1 * delta + 2.0 * 11.0 * u * c + exp * c).muli(mv).muli(absGrad).addi(floor);
        INDArray upMagnitude = mg.mul(c).muli(absGrad).addi(upBound);
        INDArray gateMagnitude = mv.mul(1.1 * c).muli(absGrad).addi(gateBound);

        // dWGate = x^T dGate, dWUp = x^T dUp: M-term contractions.
        INDArray dWGate = Nd4j.matmul(absX, gateBound, true, false, false)
                .addi(boundFromMagnitude(Nd4j.matmul(absX, gateMagnitude, true, false, false), m, u));
        INDArray dWUp = Nd4j.matmul(absX, upBound, true, false, false)
                .addi(boundFromMagnitude(Nd4j.matmul(absX, upMagnitude, true, false, false), m, u));
        // dX = dGate wGate^T + dUp wUp^T: N-term contractions, then one add per side.
        INDArray gateTerm = Nd4j.matmul(gateMagnitude, absGate, false, true, false);
        INDArray upTerm = Nd4j.matmul(upMagnitude, absUp, false, true, false);
        INDArray dX = Nd4j.matmul(gateBound, absGate, false, true, false)
                .addi(Nd4j.matmul(upBound, absUp, false, true, false))
                .addi(boundFromMagnitude(gateTerm, n, u))
                .addi(boundFromMagnitude(upTerm, n, u))
                .addi(gateTerm.add(upTerm).muli(2.0 * u));
        return new INDArray[]{dX, dWGate, dWUp};
    }

    /**
     * ADR-0141 case (3)'s finite-terms magnitudes of the {@code fused_gemm_swiglu_bp} outputs, paired with
     * {@link #swigluBackwardBounds} through {@link #toleranceOf}: per output element, the largest magnitude FINITE
     * terms alone reach in ANY accumulation feeding it, over {@link #finiteAbs} operands of the same chain. The
     * stages are the recompute GEMMs {@code g = x wGate} and {@code v = x wUp} (K terms), the swish_mul_bp
     * derivative's elementwise {@code dUp = h silu(g)} and {@code dGate = h v silu'(g)} ({@code |silu(g)| <= |g|},
     * {@code |silu'| <= 1.1}, each side's {@code |g|} within {@code c} of its finite terms), then the gradient GEMMs
     * {@code dWGate = x^T dGate}, {@code dWUp = x^T dUp} (M terms) and {@code dX = dGate wGate^T + dUp wUp^T}
     * (N terms). A stage element that overflows the accumulator contaminates every gradient element that reads it,
     * whatever that GEMM's own magnitude: {@code [m, n]} of g, v, dGate or dUp is read by row m of dX, and column n
     * of dWGate (g, v, dGate) and of dWUp (g, dUp). That is the PeftMatmulBound {@code *FiniteMagnitude} rule.
     * There, +inf, -inf, NaN or a bounded value are all legitimate readings, and a vendor GEMM's own K fold (with
     * or without fusion) decides which one an element lands on.
     *
     * @param unitRoundoff the storage's unit roundoff ({@link #unitRoundoff(DataType)})
     * @return {dX [M, K], dWGate [K, N], dWUp [K, N]}, as DOUBLE, shaped as {@link #swigluBackwardBounds} returns them
     */
    public static INDArray[] swigluBackwardFiniteMagnitudes(INDArray x, INDArray wGate, INDArray wUp,
                                                            INDArray gradOut, double unitRoundoff) {
        long k = x.size(x.rank() - 1);
        long n = wGate.size(1);
        long m = x.length() / k;
        INDArray finiteX = finiteAbs(x).reshape('c', m, k);
        INDArray finiteGate = finiteAbs(wGate);
        INDArray finiteUp = finiteAbs(wUp);
        INDArray finiteGrad = finiteAbs(gradOut).reshape('c', m, n);
        INDArray mg = Nd4j.matmul(finiteX, finiteGate);
        INDArray mv = Nd4j.matmul(finiteX, finiteUp);
        double u = unitRoundoff;
        double gamma = k * u / (1.0 - k * u);
        double c = (1.0 + gamma) * (1.0 + u);
        INDArray up = mg.mul(c).muli(finiteGrad);
        INDArray gate = mv.mul(1.1 * c).muli(finiteGrad);
        INDArray dWGate = Nd4j.matmul(finiteX, gate, true, false, false);
        INDArray dWUp = Nd4j.matmul(finiteX, up, true, false, false);
        INDArray dX = Nd4j.matmul(gate, finiteGate, false, true, false)
                .addi(Nd4j.matmul(up, finiteUp, false, true, false));
        int rows = (int) m, cols = (int) n;
        return new INDArray[]{
                raisedToStage(dX, stageMaxima(elementwiseMax(mg, mv, gate, up), rows, cols, true), true),
                raisedToStage(dWGate, stageMaxima(elementwiseMax(mg, mv, gate), rows, cols, false), false),
                raisedToStage(dWUp, stageMaxima(elementwiseMax(mg, up), rows, cols, false), false)};
    }

    /** The elementwise maximum of equally shaped stages, in 'c' order. */
    private static double[] elementwiseMax(INDArray... stages) {
        double[] max = stages[0].castTo(DataType.DOUBLE).dup('c').data().asDouble();
        for (int s = 1; s < stages.length; s++) {
            double[] values = stages[s].castTo(DataType.DOUBLE).dup('c').data().asDouble();
            for (int i = 0; i < max.length; i++) max[i] = Math.max(max[i], values[i]);
        }
        return max;
    }

    /** Per-row ({@code perRow}) or per-column maxima of a {@code [rows, cols]} stage held in 'c' order. */
    private static double[] stageMaxima(double[] stage, int rows, int cols, boolean perRow) {
        double[] maxima = new double[perRow ? rows : cols];
        for (int i = 0; i < stage.length; i++) {
            int at = perRow ? i / cols : i % cols;
            maxima[at] = Math.max(maxima[at], stage[i]);
        }
        return maxima;
    }

    /** {@code total} ({@code [rows, cols]}) with each element raised to its row's ({@code perRow}) or its column's
     *  stage maximum. */
    private static INDArray raisedToStage(INDArray total, double[] maxima, boolean perRow) {
        double[] values = total.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        int cols = (int) total.size(1);
        for (int i = 0; i < values.length; i++)
            values[i] = Math.max(values[i], maxima[perRow ? i / cols : i % cols]);
        return Nd4j.createFromArray(values).reshape(total.shape());
    }

    /**
     * The per-element bound for the combined {@code fused_rms_norm_swiglu} CONTRACT row
     * (fused_llm_ops.cpp; KernelSpecOpTable.cpp's {@code MatmulExpansion::FUSED_GEMM_SWIGLU} row
     * with {@code matmulArgs.rmsNormContractions == true}, ContractTemplates.cpp's
     * {@code matmulProgramOf}): the swiglu projection of {@link #rmsNormLinearBound}'s own {@code
     * L = x r gamma} against {@code wGate}/{@code wUp} instead of raw {@code x}:
     * {@code out = R(R(g * R(sigmoid(g))) * v)}, {@code g = R(L * wGate)}, {@code v = R(L * wUp)}.
     *
     * <p>{@code L} itself carries the RMS normalization's own relative error {@code dL = gamma_K /
     * 2 + 6u} ({@link #rmsNormLinearBound}'s derivation), which the two GEMMs (gate, up) carry into
     * their own contraction at the same order as that contraction's own {@code gamma_K} term --
     * {@link #rmsNormLinearBound} absorbs the identical {@code dL} into {@link #boundFromMagnitude}
     * by inflating the gamma-term's {@code k} to {@code K + K/2 + 6} rather than adding a separate
     * term (gamma grows faster than linearly in {@code k}, so this stays a sound upper bound); this
     * reuses that same inflation for {@link #swigluBound}'s {@code gamma}/{@code contraction}
     * terms, which both of {@code dG}/{@code dV} scale with.
     *
     * <p>Since ADR-0141's leftPrologueReadsPasses fix, {@code matmulProgramOf}'s
     * {@code rmsNormContractions} branch (ContractTemplates.cpp) reuses {@code
     * rmsNormLinearProgram}'s now-native-order {@code leftPrologue}/{@code passes} unchanged for
     * BOTH the gate and up GEMMs, and its own epilogue no longer re-scales either accumulator by
     * {@code inv} a second time -- this bound's {@code normalized} (computed once, before both
     * GEMMs, exactly as {@code rmsNormLinearBound} does) models that same order.
     *
     * @param x            operand 0, {@code [..., K]}
     * @param gamma        operand 1, {@code [K]}
     * @param wGate        operand 2, {@code [K, N]}
     * @param wUp          operand 3, {@code [K, N]}
     * @param epsilon      the row's epsilon
     * @param unitRoundoff the output storage's unit roundoff ({@link #unitRoundoff(DataType)})
     * @param vendorExpUlp the lane's declared {@code exp} deviation from native, in ULP of the output dtype
     *                     ({@link #vendorExpUlp}; {@code 0} for a lane whose {@code exp} is native's), the
     *                     {@link #swigluBound} term
     * @return the bound, shaped {@code [prod(leading dims of x), N]}, as DOUBLE
     */
    public static INDArray fusedRmsNormSwigluBound(INDArray x, INDArray gamma, INDArray wGate, INDArray wUp,
                                                    double epsilon, double unitRoundoff, double vendorExpUlp) {
        long k = x.size(x.rank() - 1);
        long kEff = k + k / 2 + 6;
        INDArray rows = x.castTo(DataType.DOUBLE).reshape('c', x.length() / k, k).dup();
        INDArray meanSquare = rows.mul(rows).mean(true, 1).addi(epsilon);
        INDArray normalized = rows.diviColumnVector(Transforms.sqrt(meanSquare, true))
                .muliRowVector(gamma.castTo(DataType.DOUBLE).reshape(1, k));
        INDArray absNormalized = Transforms.abs(normalized, true);
        INDArray gateMagnitude = Nd4j.matmul(absNormalized, Transforms.abs(wGate.castTo(DataType.DOUBLE), true));
        INDArray upMagnitude = Nd4j.matmul(absNormalized, Transforms.abs(wUp.castTo(DataType.DOUBLE), true));
        double u = unitRoundoff;
        double gamma_ = kEff * u / (1.0 - kEff * u);
        double c = (1.0 + gamma_) * (1.0 + u);
        double contraction = 2.0 * gamma_ + 2.0 * u * (1.0 + gamma_);
        double perProduct = 2.1 * c * contraction + 2.0 * 7.1 * u * c * c + 2.0 * u * vendorExpUlp * c * c;
        double floor = unitRoundoff < FLOAT_UNIT_ROUNDOFF ? Double.MIN_NORMAL : Float.MIN_NORMAL;
        return gateMagnitude.muli(upMagnitude).muli(perProduct).addi(floor);
    }

    /**
     * The per-element bound for {@code y = gated wDown}, {@code gated = swiglu(rms_norm(x, gamma) wGate,
     * rms_norm(x, gamma) wUp)}: a down projection after the swiglu of {@link #fusedRmsNormSwigluBound}, both sides
     * folding its {@code H}-term contraction in an order of their own. With {@code B} that bound on
     * {@code |gated_native - gated_lane|} (which bounds {@code |gated_native - gated_exact|} as well):
     * <ul>
     *   <li>the two sides' operands differ by at most {@code B}, which the contraction carries into at most
     *       {@code sum_j B_j |wDown_j|};</li>
     *   <li>each side's own contraction of its own operand is held to {@link #boundFromMagnitude} over
     *       {@code M = sum_j (|gated_native_j| + B_j) |wDown_j|}, every operand of either side being within {@code B} of
     *       native's.</li>
     * </ul>
     *
     * @param x            the rms_norm input, {@code [..., K]}
     * @param gamma        the rms_norm gain, {@code [K]}
     * @param wGate        {@code [K, H]}
     * @param wUp          {@code [K, H]}
     * @param wDown        {@code [H, N]}
     * @param gated        native's own swiglu output, {@code [prod(leading dims of x), H]}
     * @param epsilon      the rms_norm epsilon
     * @param unitRoundoff the output storage's unit roundoff ({@link #unitRoundoff(DataType)})
     * @param vendorExpUlp the lane's declared {@code exp} deviation from native ({@link #vendorExpUlp})
     * @return the bound, shaped {@code [prod(leading dims of x), N]}, as DOUBLE
     */
    public static INDArray rmsNormSwigluDownBound(INDArray x, INDArray gamma, INDArray wGate, INDArray wUp,
                                                   INDArray wDown, INDArray gated, double epsilon,
                                                   double unitRoundoff, double vendorExpUlp) {
        INDArray gatedBound = fusedRmsNormSwigluBound(x, gamma, wGate, wUp, epsilon, unitRoundoff, vendorExpUlp);
        long hidden = wDown.size(0);
        INDArray absDown = Transforms.abs(wDown.castTo(DataType.DOUBLE), true);
        INDArray absGated = Transforms.abs(gated.castTo(DataType.DOUBLE), true).reshape('c', gatedBound.shape());
        INDArray propagated = Nd4j.matmul(gatedBound, absDown);
        INDArray magnitude = Nd4j.matmul(absGated.addi(gatedBound), absDown);
        return boundFromMagnitude(magnitude, hidden, unitRoundoff).addi(propagated);
    }

    /**
     * The per-element bound for an {@code RMS_NORM_LINEAR} CONTRACT row (rms_norm_linear,
     * llm_ops.cpp): {@code out = L w} with {@code L = x r gamma}, {@code r = 1 / sqrt(mean_K(x^2) + eps)}
     * per row. Each side forms {@code L} from a K-term sum of squares (relative error at most
     * {@code gamma_K}, halved through the square root), the eps add, the root and the reciprocal
     * ({@code 3u}) and the two scalings ({@code 2u}), with one more storage round ({@code u}): within
     * {@code dL = gamma_K / 2 + 6u} of the exact {@code |L|}. The two sides' operands therefore
     * differ by at most {@code 2 dL |L|}, which the contraction carries into at most
     * {@code 2 dL M}, {@code M = sum_k |L_k||w_k|} -- the same order of term as the contraction's own
     * {@code 2 gamma_K M}. {@link #boundFromMagnitude} over {@code M} with
     * {@code k = K + K/2 + 6} states both (gamma grows faster than linearly in k).
     *
     * <p>This {@code normalized}/{@code L} computed BEFORE the {@code w} contraction is exactly
     * native's own order (helpers/cpu/rms_norm.cpp's {@code rmsNormLinear_}: {@code rmsNorm_}
     * materializes {@code normX = (x * inv) * gamma} first, then {@code MmulHelper::mmul}s it
     * against {@code w}) and, since ADR-0141's leftPrologueReadsPasses fix
     * (ContractTemplates.cpp's {@code rmsNormLinearProgram}), the CENTRAL contract's order too --
     * never a post-contraction rescale of the raw {@code sum (x*gamma)*w} by {@code rsqrt}, which
     * would contract a differently (and sometimes much more extreme) scaled magnitude and so is
     * not what this bound's own derivation (or the {@code gamma_K}/{@code dL} terms above) models.
     *
     * @param x            operand 0, {@code [..., K]}
     * @param gamma        operand 1, {@code [K]}
     * @param w            operand 2, {@code [K, N]}
     * @param epsilon      the row's epsilon
     * @param unitRoundoff the output storage's unit roundoff ({@link #unitRoundoff(DataType)})
     * @param addends      each elementwise term an epilogue adds to the result with its own rounding, shaped like
     *                     it ({@link #boundFromMagnitude})
     * @return the bound, shaped {@code [prod(leading dims of x), N]}, as DOUBLE
     */
    public static INDArray rmsNormLinearBound(INDArray x, INDArray gamma, INDArray w, double epsilon,
                                              double unitRoundoff, INDArray... addends) {
        long k = x.size(x.rank() - 1);
        INDArray rows = x.castTo(DataType.DOUBLE).reshape('c', x.length() / k, k).dup();
        INDArray meanSquare = rows.mul(rows).mean(true, 1).addi(epsilon);
        INDArray normalized = rows.diviColumnVector(Transforms.sqrt(meanSquare, true))
                .muliRowVector(gamma.castTo(DataType.DOUBLE).reshape(1, k));
        INDArray magnitude = Nd4j.matmul(Transforms.abs(normalized, true), Transforms.abs(w.castTo(DataType.DOUBLE), true));
        return boundFromMagnitude(magnitude, k + k / 2 + 6, unitRoundoff, addends);
    }

    /**
     * ADR-0141 case (3)'s finite-terms magnitude of a {@code FUSED_GEMM_SWIGLU} CONTRACT row, paired with
     * {@link #swigluBound} through {@link #toleranceOf}. The row computes {@code out = R(R(g * R(sigmoid(g))) * v)},
     * so element {@code [m, n]} reads only {@code g[m, n]} and {@code v[m, n]}. Its stages are the two K-term GEMMs'
     * finite terms {@code Mg} and {@code Mv} (over {@link #finiteAbs} operands), the tail
     * {@code |silu(g) v| <= c^2 Mg Mv}, and each epilogue addend's sum.
     *
     * @return shaped {@code [prod(leading dims of x), N]}, as DOUBLE, like {@link #swigluBound}
     */
    public static INDArray swigluFiniteMagnitude(INDArray x, INDArray wGate, INDArray wUp, double unitRoundoff,
                                                 INDArray... addends) {
        long k = x.size(x.rank() - 1);
        INDArray finiteX = finiteAbs(x).reshape('c', x.length() / k, k);
        INDArray mg = Nd4j.matmul(finiteX, finiteAbs(wGate));
        INDArray mv = Nd4j.matmul(finiteX, finiteAbs(wUp));
        return gatedTailFiniteMagnitude(mg, mv, k, unitRoundoff, null, addends);
    }

    /**
     * ADR-0141 case (3)'s finite-terms magnitude of the {@code fused_rms_norm_swiglu} CONTRACT row, paired with
     * {@link #fusedRmsNormSwigluBound}: the rms_norm stages of {@link #rmsNormFiniteNormalized} (row-wide), then
     * {@link #swigluFiniteMagnitude}'s gate/up GEMMs over the finite {@code |L|} and their tail.
     *
     * @return shaped {@code [prod(leading dims of x), N]}, as DOUBLE, like {@link #fusedRmsNormSwigluBound}
     */
    public static INDArray fusedRmsNormSwigluFiniteMagnitude(INDArray x, INDArray gamma, INDArray wGate,
                                                             INDArray wUp, double epsilon, double unitRoundoff) {
        long k = x.size(x.rank() - 1);
        double[] rowStage = new double[(int) (x.length() / k)];
        INDArray normalized = rmsNormFiniteNormalized(x, gamma, epsilon, rowStage);
        INDArray mg = Nd4j.matmul(normalized, finiteAbs(wGate));
        INDArray mv = Nd4j.matmul(normalized, finiteAbs(wUp));
        return gatedTailFiniteMagnitude(mg, mv, k + k / 2 + 6, unitRoundoff, rowStage);
    }

    /**
     * ADR-0141 case (3)'s finite-terms magnitude of an {@code RMS_NORM_LINEAR} CONTRACT row, paired with
     * {@link #rmsNormLinearBound}: the rms_norm stages of {@link #rmsNormFiniteNormalized} (row-wide), the K-term
     * contraction of the finite {@code |L|} against {@code |w|}, and each epilogue addend's sum.
     *
     * @return shaped {@code [prod(leading dims of x), N]}, as DOUBLE, like {@link #rmsNormLinearBound}
     */
    public static INDArray rmsNormLinearFiniteMagnitude(INDArray x, INDArray gamma, INDArray w, double epsilon,
                                                        INDArray... addends) {
        long k = x.size(x.rank() - 1);
        double[] rowStage = new double[(int) (x.length() / k)];
        INDArray normalized = rmsNormFiniteNormalized(x, gamma, epsilon, rowStage);
        INDArray magnitude = Nd4j.matmul(normalized, finiteAbs(w));
        for (INDArray addend : addends) magnitude.addi(finiteAbs(addend).reshape('c', magnitude.shape()));
        return raisedToStage(magnitude, rowStage, true);
    }

    /**
     * rms_norm's finite-terms stages, in native's own order (helpers/cpu/rms_norm.cpp {@code rmsNorm_}). The
     * accumulator folds the row's full sum of squares {@code S} (divided by the row length only afterwards), then
     * every element is scaled as {@code (x * inv) * gamma}, {@code inv = 1 / sqrt(S / K + eps)}. Over
     * {@link #finiteAbs} operands this returns the finite {@code |L| = |x| r |gamma|} ({@code [M, K]}) and fills
     * {@code rowStage[m]} with {@code max(S_m, max_k |x| r, max_k |L|)}. Every output element of row m reads that
     * row's {@code inv}, so an overflowing row stage contaminates the whole output row.
     */
    private static INDArray rmsNormFiniteNormalized(INDArray x, INDArray gamma, double epsilon, double[] rowStage) {
        int k = (int) x.size(x.rank() - 1);
        int m = rowStage.length;
        double[] values = finiteAbs(x).dup('c').data().asDouble();
        double[] scale = finiteAbs(gamma).dup('c').data().asDouble();
        double[] normalized = new double[values.length];
        for (int row = 0; row < m; row++) {
            double sumSquares = 0.0;
            for (int j = 0; j < k; j++) sumSquares += values[row * k + j] * values[row * k + j];
            double r = 1.0 / Math.sqrt(sumSquares / k + epsilon);
            double stage = sumSquares;
            for (int j = 0; j < k; j++) {
                double v = values[row * k + j];
                // A zero term stays zero: an all-zero row with eps = 0 has an infinite r, but no finite term to scale.
                double scaled = v == 0.0 ? 0.0 : v * r;
                double l = scaled * scale[j];
                normalized[row * k + j] = l;
                stage = Math.max(stage, Math.max(scaled, l));
            }
            rowStage[row] = stage;
        }
        return Nd4j.createFromArray(normalized).reshape('c', m, k);
    }

    /** The swiglu tail's stages over {@code [M, N]} gate/up finite magnitudes: {@code max(Mg, Mv, c^2 Mg Mv)},
     *  each epilogue addend's sum, and (when given) each row raised to its rms_norm stage maximum. */
    private static INDArray gatedTailFiniteMagnitude(INDArray mg, INDArray mv, long k, double unitRoundoff,
                                                     double[] rowStage, INDArray... addends) {
        double u = unitRoundoff;
        double gamma = k * u / (1.0 - k * u);
        double c = (1.0 + gamma) * (1.0 + u);
        INDArray tail = mg.mul(c * c).muli(mv);
        for (INDArray addend : addends) tail.addi(finiteAbs(addend).reshape('c', tail.shape()));
        INDArray magnitude = Nd4j.createFromArray(elementwiseMax(mg, mv, tail)).reshape('c', mg.shape());
        return rowStage == null ? magnitude : raisedToStage(magnitude, rowStage, true);
    }

    /**
     * The per-element bound for an ATTENTION row ({@code dot_product_attention}, {@code
     * dot_product_attention_v2}, {@code flash_attention}, {@code grouped_query_attention}, {@code
     * onnx_multi_head_attention}, {@code sliding_window_attention}) a lane composes from its own primitives
     * (AttentionWholeTemplates.h) against native's fused kernel. Both evaluate {@code out = P V},
     * {@code P = softmax(s)}, {@code s = alpha Q K^T + bias} under the one AttentionContract, and differ only in
     * the summation order of the two contractions, in the softmax's own sum, and in the evaluation of {@code exp}
     * (a lane that evaluates it with the target's own library declares how far that sits from native in
     * TranscendentalUlpBounds.h; {@code vendorExpUlp} is that declared share in ULP of the output dtype, {@code 0}
     * for a lane whose {@code exp} is native's). Per query row, with {@code u} the output storage's unit roundoff
     * and every key counted (a superset of the keys a mask admits, so the bound only widens):
     * <ul>
     *   <li>the two sides' logits differ by at most {@code d_j}, this class's own contraction bound over
     *       {@code M_j = |alpha| sum_d |q_d k_jd|} with the bias as a separately rounded addend
     *       ({@link #boundFromMagnitude}, {@code K = headDim});</li>
     *   <li>each side's exponent argument is {@code s_j - max s}, so the arguments differ by at most
     *       {@code z = 2 max_j d_j + 2 u (max s - min s)}: both sides' logits, the two maxima, and the rounding of
     *       the subtraction;</li>
     *   <li>every softmax weight then differs by the relative amount {@code rho = expm1(2 (z + 2 u vendorExpUlp) +
     *       2 gamma_Tk + 3 u)}: the normalizer carries the same {@code z}, its sum of at most {@code Tk} positive
     *       terms is within {@code gamma_Tk} on each side (taken at the storage roundoff, which also covers a lane
     *       that accumulates in storage), and the division rounds once more per side;</li>
     *   <li>{@code sum_j P_j |v_jd| <= max_j |v_jd| = m_d} (the weights are a convex combination), so the output
     *       differs by {@code rho (1 + rho) m_d} from the moved weights, by {@link #boundFromMagnitude}'s own
     *       contraction term over {@code (1 + rho) m_d} with {@code K = Tk} (association and the store round), and
     *       by {@code 2 gamma_Tk (1 + rho) m_d} when the second contraction accumulates in storage.</li>
     * </ul>
     * A wrong term -- a dropped bias, a mask on the wrong side of the diagonal, a window off by one, a missing
     * KV head -- moves an output by the size of a value, past this bound by orders of magnitude at FLOAT and HALF.
     *
     * @param query        {@code [B, heads, Tq, D]}
     * @param key          {@code [B, kvHeads, Tk, D]} (every key the call attends, a past buffer included)
     * @param value        {@code [B, kvHeads, Tk, Dv]}
     * @param bias         the additive logits bias {@code [B, heads, Tq, Tk]}, or {@code null}
     * @param scale        the logits scale the call applies (its resolved value, never {@code 0 = auto})
     * @param unitRoundoff the output storage's unit roundoff ({@link #unitRoundoff(DataType)})
     * @param vendorExpUlp the lane's declared {@code exp} deviation from native, in ULP of the output dtype
     * @return the bound, {@code [B, heads, Tq, Dv]}, as DOUBLE
     */
    public static INDArray attentionBound(INDArray query, INDArray key, INDArray value, INDArray bias, double scale,
                                          double unitRoundoff, double vendorExpUlp) {
        return attentionBound(query, key, value, bias, scale, unitRoundoff, vendorExpUlp, null);
    }

    /**
     * {@link #attentionBound(INDArray, INDArray, INDArray, INDArray, double, double, double)} for a call that scales
     * each softmax weight by a per-weight factor {@code w_j >= 0} before the second contraction. That is inverted
     * dropout: {@code dot_product_attention_v2} in training, FlashAttentionHelper::forwardMasked step 3, forms
     * {@code Pd = P keep / (1 - p)}, so {@code w_j} is {@code 0} or {@code 1 / (1 - p)}. Both sides draw the same keep
     * mask (the caller checks it bit for bit), so {@code w} is common and the only new term is the one rounding of
     * {@code P w}. Each side's dropped weight is within {@code (1 + u)} of {@code w} times its own {@code P}, so the
     * two sides' dropped weights differ by the relative amount {@code rho_d = (1 + rho)(1 + u) / (1 - u) - 1}, and the
     * convex-combination step becomes {@code sum_j P_j w_j |v_jd| <= max_j w_j |v_jd| = m_d}. The bound is
     * attentionBound's own formula with {@code rho_d} and that {@code m_d}. {@code keepScale == null} means
     * {@code w = 1} with no extra rounding: exactly attentionBound.
     *
     * @param keepScale the per-weight factor {@code [B, heads, Tq, Tk]} (finite, nonnegative), or {@code null}
     * @return the bound, {@code [B, heads, Tq, Dv]}, as DOUBLE
     */
    public static INDArray attentionBound(INDArray query, INDArray key, INDArray value, INDArray bias, double scale,
                                          double unitRoundoff, double vendorExpUlp, INDArray keepScale) {
        if (query.rank() != 4 || key.rank() != 4 || value.rank() != 4)
            throw new IllegalArgumentException("attentionBound takes [B, heads, seq, dim] operands");
        final int batch = (int) query.size(0);
        final int heads = (int) query.size(1);
        final int rows = (int) query.size(2);
        final int dim = (int) query.size(3);
        final int kvHeads = (int) key.size(1);
        final int keys = (int) key.size(2);
        final int valueDim = (int) value.size(3);
        if (kvHeads < 1 || heads % kvHeads != 0 || key.size(0) != batch || value.size(0) != batch
                || value.size(1) != kvHeads || value.size(2) != keys || key.size(3) != dim)
            throw new IllegalArgumentException("attentionBound: the operands' batch, head, key or width extents differ");
        if (bias != null && (bias.rank() != 4 || bias.size(0) != batch || bias.size(1) != heads
                || bias.size(2) != rows || bias.size(3) != keys))
            throw new IllegalArgumentException("attentionBound takes the full [B, heads, Tq, Tk] bias");
        final int group = heads / kvHeads;
        final double[] q = query.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        final double[] k = key.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        final double[] v = value.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        final double[] b = bias == null ? null : bias.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        final double[] w = keepScaleValues(keepScale, batch, heads, rows, keys, "attentionBound");

        final double[] relative = droppedRelative(softmaxRowRelative(q, k, b, batch, heads, kvHeads, rows, keys, dim,
                scale, unitRoundoff, vendorExpUlp), w, unitRoundoff);

        final double u = unitRoundoff;
        final double accumulatorRoundoff = Math.min(u, FLOAT_UNIT_ROUNDOFF);
        final double gammaKeys = keys * accumulatorRoundoff / (1.0 - keys * accumulatorRoundoff);
        final int outputCount = batch * heads * rows * valueDim;
        final double[] valueMagnitude = new double[outputCount];
        final double[] weighted = new double[outputCount];
        for (int bi = 0; bi < batch; bi++) {
            for (int h = 0; h < heads; h++) {
                final int kvh = h / group;
                for (int i = 0; i < rows; i++) {
                    final int row = (bi * heads + h) * rows + i;
                    final double rho = relative[row];
                    for (int e = 0; e < valueDim; e++) {
                        double largest = 0.0;
                        for (int j = 0; j < keys; j++) {
                            final double factor = w == null ? 1.0 : w[row * keys + j];
                            largest = Math.max(largest,
                                    factor * Math.abs(v[((bi * kvHeads + kvh) * keys + j) * valueDim + e]));
                        }
                        valueMagnitude[row * valueDim + e] = largest;
                        weighted[row * valueDim + e] = largest * (1.0 + rho);
                    }
                }
            }
        }
        final double[] contraction = boundFromMagnitude(Nd4j.createFromArray(weighted), keys, unitRoundoff)
                .dup('c').data().asDouble();
        final double[] bound = new double[outputCount];
        for (int row = 0; row < relative.length; row++) {
            final double rho = relative[row];
            for (int e = 0; e < valueDim; e++) {
                final int at = row * valueDim + e;
                bound[at] = contraction[at] + rho * (1.0 + rho) * valueMagnitude[at] + 2.0 * gammaKeys * weighted[at];
            }
        }
        return Nd4j.createFromArray(bound).reshape('c', batch, heads, rows, valueDim);
    }

    /**
     * The per-element bound on the softmax WEIGHTS {@code P = softmax(alpha Q K^T + bias)} of an ATTENTION row that
     * publishes them ({@code dot_product_attention}'s withWeights output, {@code dot_product_attention_v2}'s scores),
     * under exactly {@link #attentionBound}'s hypotheses: every weight of query row {@code r} differs between the two
     * sides by the relative amount {@code rho_r} that bound derives (the logits' contraction bound, the max shift, the
     * declared {@code exp} share, the normalizer's sum and the divide), so
     * {@code |P_a - P_b| <= rho_r (1 + rho_r) |P| + MIN_NORMAL} with {@code P} either side's stored weight. The floor
     * is {@link #boundFromMagnitude}'s: one flushed subnormal of the accumulator (DOUBLE's for a DOUBLE contraction,
     * FLOAT32's for every narrower one). A weight that underflows to zero on one side and stays subnormal on the other
     * is otherwise held to a bound of exactly zero. The weights are stored as FLOAT or DOUBLE in every caller (the
     * dot_product_attention / _v2 cells), so storage rounding adds no term beyond {@code rho} and this floor.
     *
     * @param query    {@code [B, heads, Tq, D]}
     * @param key      {@code [B, kvHeads, Tk, D]}
     * @param bias     the additive logits bias {@code [B, heads, Tq, Tk]}, or {@code null}
     * @param weights  the stored weights the bound scales, {@code [B, heads, Tq, Tk]}
     * @return the bound, {@code [B, heads, Tq, Tk]}, as DOUBLE
     */
    public static INDArray attentionWeightsBound(INDArray query, INDArray key, INDArray bias, double scale,
                                                 double unitRoundoff, double vendorExpUlp, INDArray weights) {
        return attentionWeightsBound(query, key, bias, scale, unitRoundoff, vendorExpUlp, null, weights);
    }

    /**
     * {@link #attentionWeightsBound(INDArray, INDArray, INDArray, double, double, double, INDArray)} for weights a
     * call published after scaling them by {@code keepScale}: the dropped weights {@code Pd = P w} of
     * {@code dot_product_attention_v2} in training. They differ by
     * {@code rho_d = (1 + rho)(1 + u) / (1 - u) - 1}, the relative difference
     * {@link #attentionBound(INDArray, INDArray, INDArray, INDArray, double, double, double, INDArray)} derives, so
     * {@code |Pd_a - Pd_b| <= rho_d (1 + rho_d) |Pd| + MIN_NORMAL}, with {@code Pd} either side's stored weight.
     * {@code keepScale == null} is the undropped weights' bound.
     *
     * @param keepScale the per-weight factor {@code [B, heads, Tq, Tk]} (finite, nonnegative), or {@code null}
     * @param weights   the stored (dropped) weights the bound scales, {@code [B, heads, Tq, Tk]}
     * @return the bound, {@code [B, heads, Tq, Tk]}, as DOUBLE
     */
    public static INDArray attentionWeightsBound(INDArray query, INDArray key, INDArray bias, double scale,
                                                 double unitRoundoff, double vendorExpUlp, INDArray keepScale,
                                                 INDArray weights) {
        if (query.rank() != 4 || key.rank() != 4 || weights.rank() != 4)
            throw new IllegalArgumentException("attentionWeightsBound takes [B, heads, seq, dim] operands");
        final int batch = (int) query.size(0);
        final int heads = (int) query.size(1);
        final int rows = (int) query.size(2);
        final int dim = (int) query.size(3);
        final int kvHeads = (int) key.size(1);
        final int keys = (int) key.size(2);
        if (kvHeads < 1 || heads % kvHeads != 0 || key.size(0) != batch || key.size(3) != dim)
            throw new IllegalArgumentException("attentionWeightsBound: the operands' batch, head or width extents differ");
        if (weights.size(0) != batch || weights.size(1) != heads || weights.size(2) != rows || weights.size(3) != keys)
            throw new IllegalArgumentException("attentionWeightsBound takes the full [B, heads, Tq, Tk] weights");
        if (bias != null && (bias.rank() != 4 || bias.size(0) != batch || bias.size(1) != heads
                || bias.size(2) != rows || bias.size(3) != keys))
            throw new IllegalArgumentException("attentionWeightsBound takes the full [B, heads, Tq, Tk] bias");
        final double[] q = query.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        final double[] k = key.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        final double[] b = bias == null ? null : bias.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        final double[] p = weights.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        final double[] w = keepScaleValues(keepScale, batch, heads, rows, keys, "attentionWeightsBound");
        final double[] relative = droppedRelative(softmaxRowRelative(q, k, b, batch, heads, kvHeads, rows, keys, dim,
                scale, unitRoundoff, vendorExpUlp), w, unitRoundoff);
        final double floor = unitRoundoff < FLOAT_UNIT_ROUNDOFF ? Double.MIN_NORMAL : Float.MIN_NORMAL;
        final double[] bound = new double[p.length];
        for (int row = 0; row < relative.length; row++) {
            final double rho = relative[row];
            for (int j = 0; j < keys; j++) {
                final int at = row * keys + j;
                bound[at] = rho * (1.0 + rho) * Math.abs(p[at]) + floor;
            }
        }
        return Nd4j.createFromArray(bound).reshape('c', batch, heads, rows, keys);
    }

    /**
     * {@link #attentionBound}'s per-query-row relative weight difference {@code rho}: the logits differ by at most
     * {@code d_j} ({@link #boundFromMagnitude} over {@code M_j = |alpha| sum_d |q_d k_jd|}, the bias a separately
     * rounded addend, {@code K = headDim}); the exponent arguments by {@code z = 2 max_j d_j + 2 u (max s - min s)};
     * every weight by {@code rho = expm1(2 (z + 2 u vendorExpUlp) + 2 gamma_Tk + 3 u)}. Indexed by
     * {@code (b * heads + h) * Tq + i}.
     */
    private static double[] softmaxRowRelative(double[] q, double[] k, double[] b, int batch, int heads, int kvHeads,
                                               int rows, int keys, int dim, double scale, double unitRoundoff,
                                               double vendorExpUlp) {
        final double[][] logits = logitsAndBounds(q, k, b, batch, heads, kvHeads, rows, keys, dim, scale, unitRoundoff);
        final double[] logit = logits[0];
        final double[] logitBound = logits[1];

        final double u = unitRoundoff;
        final double accumulatorRoundoff = Math.min(u, FLOAT_UNIT_ROUNDOFF);
        final double gammaKeys = keys * accumulatorRoundoff / (1.0 - keys * accumulatorRoundoff);
        final double exponentRelative = vendorExpUlp * 2.0 * u;
        final double[] relative = new double[batch * heads * rows];
        for (int row = 0; row < relative.length; row++) {
            final int base = row * keys;
            double largestLogitBound = 0.0;
            double highest = Double.NEGATIVE_INFINITY;
            double lowest = Double.POSITIVE_INFINITY;
            for (int j = 0; j < keys; j++) {
                largestLogitBound = Math.max(largestLogitBound, logitBound[base + j]);
                highest = Math.max(highest, logit[base + j]);
                lowest = Math.min(lowest, logit[base + j]);
            }
            final double argument = 2.0 * largestLogitBound + 2.0 * u * (highest - lowest);
            relative[row] = Math.expm1(2.0 * (argument + exponentRelative) + 2.0 * gammaKeys + 3.0 * u);
        }
        return relative;
    }

    /**
     * The per-element bound on the LOGITS {@code s = alpha Q K^T + bias} of an ATTENTION row that publishes them
     * ({@code dot_product_attention_v2}'s logits output): the {@code d_j} that
     * {@link #attentionBound} derives its {@code rho} from, i.e. {@link #boundFromMagnitude} over
     * {@code M_j = |alpha| sum_d |q_d k_jd|} with the bias a separately rounded addend and {@code K = headDim}. A key
     * the call excludes holds {@code -inf} on both sides, which {@link #assertWithin} requires exactly; counting it
     * here only widens the bound.
     *
     * @param query {@code [B, heads, Tq, D]}
     * @param key   {@code [B, kvHeads, Tk, D]}
     * @param bias  the additive logits bias {@code [B, heads, Tq, Tk]}, or {@code null}
     * @return the bound, {@code [B, heads, Tq, Tk]}, as DOUBLE
     */
    public static INDArray attentionLogitsBound(INDArray query, INDArray key, INDArray bias, double scale,
                                                double unitRoundoff) {
        if (query.rank() != 4 || key.rank() != 4)
            throw new IllegalArgumentException("attentionLogitsBound takes [B, heads, seq, dim] operands");
        final int batch = (int) query.size(0);
        final int heads = (int) query.size(1);
        final int rows = (int) query.size(2);
        final int dim = (int) query.size(3);
        final int kvHeads = (int) key.size(1);
        final int keys = (int) key.size(2);
        if (kvHeads < 1 || heads % kvHeads != 0 || key.size(0) != batch || key.size(3) != dim)
            throw new IllegalArgumentException("attentionLogitsBound: the operands' batch, head or width extents differ");
        if (bias != null && (bias.rank() != 4 || bias.size(0) != batch || bias.size(1) != heads
                || bias.size(2) != rows || bias.size(3) != keys))
            throw new IllegalArgumentException("attentionLogitsBound takes the full [B, heads, Tq, Tk] bias");
        final double[] q = query.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        final double[] k = key.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        final double[] b = bias == null ? null : bias.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        final double[] logitBound = logitsAndBounds(q, k, b, batch, heads, kvHeads, rows, keys, dim, scale,
                unitRoundoff)[1];
        return Nd4j.createFromArray(logitBound).reshape('c', batch, heads, rows, keys);
    }

    /**
     * The per-weight factor of {@link #attentionBound(INDArray, INDArray, INDArray, INDArray, double, double, double,
     * INDArray)} as c-order doubles indexed like the scores ({@code ((b * heads + h) * Tq + i) * Tk + j}), or
     * {@code null} for none. A factor that is negative or not finite has no convex-combination bound and is rejected.
     */
    private static double[] keepScaleValues(INDArray keepScale, int batch, int heads, int rows, int keys, String who) {
        if (keepScale == null) return null;
        if (keepScale.rank() != 4 || keepScale.size(0) != batch || keepScale.size(1) != heads
                || keepScale.size(2) != rows || keepScale.size(3) != keys)
            throw new IllegalArgumentException(who + " takes the full [B, heads, Tq, Tk] keep scale");
        final double[] w = keepScale.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        for (int i = 0; i < w.length; i++) {
            if (!(w[i] >= 0.0) || Double.isInfinite(w[i]))
                throw new IllegalArgumentException(who + ": keep scale element " + i + " = " + w[i]
                        + " is not a finite nonnegative factor");
        }
        return w;
    }

    /**
     * {@code rho} per query row, widened to {@code rho_d = (1 + rho)(1 + u) / (1 - u) - 1} for the one rounding of
     * {@code P w} when a keep scale is present; unchanged without one.
     */
    private static double[] droppedRelative(double[] relative, double[] keepScale, double unitRoundoff) {
        if (keepScale == null) return relative;
        final double[] dropped = new double[relative.length];
        for (int row = 0; row < relative.length; row++)
            dropped[row] = (1.0 + relative[row]) * (1.0 + unitRoundoff) / (1.0 - unitRoundoff) - 1.0;
        return dropped;
    }

    /**
     * The logits {@code s = alpha Q K^T + bias} in double and their per-element bound {@code d_j}
     * ({@link #boundFromMagnitude} over {@code M_j = |alpha| sum_d |q_d k_jd|}, the bias a separately rounded addend,
     * {@code K = headDim}), both indexed {@code ((b * heads + h) * Tq + i) * Tk + j}: {@code {logit, logitBound}}.
     * The one derivation behind {@link #softmaxRowRelative} and {@link #attentionLogitsBound}.
     */
    private static double[][] logitsAndBounds(double[] q, double[] k, double[] b, int batch, int heads, int kvHeads,
                                              int rows, int keys, int dim, double scale, double unitRoundoff) {
        final int group = heads / kvHeads;
        final int scoreCount = batch * heads * rows * keys;
        final double[] logit = new double[scoreCount];
        final double[] magnitude = new double[scoreCount];
        final double[] addend = new double[scoreCount];
        for (int bi = 0; bi < batch; bi++) {
            for (int h = 0; h < heads; h++) {
                final int kvh = h / group;
                for (int i = 0; i < rows; i++) {
                    final int qBase = ((bi * heads + h) * rows + i) * dim;
                    for (int j = 0; j < keys; j++) {
                        final int kBase = ((bi * kvHeads + kvh) * keys + j) * dim;
                        double sum = 0.0;
                        double absSum = 0.0;
                        for (int d = 0; d < dim; d++) {
                            final double product = q[qBase + d] * k[kBase + d];
                            sum += product;
                            absSum += Math.abs(product);
                        }
                        final int at = ((bi * heads + h) * rows + i) * keys + j;
                        final double add = b == null ? 0.0 : b[at];
                        logit[at] = scale * sum + add;
                        magnitude[at] = Math.abs(scale) * absSum;
                        addend[at] = Math.abs(add);
                    }
                }
            }
        }
        final double[] logitBound = boundFromMagnitude(Nd4j.createFromArray(magnitude), dim, unitRoundoff,
                Nd4j.createFromArray(addend)).dup('c').data().asDouble();
        return new double[][]{logit, logitBound};
    }

    /**
     * The bound the native online softmax carries from a declared exponential to its stored probabilities and to
     * the attention output ({@code OnlineSoftmaxTemplates.h}; the CUDA decode kernels of
     * {@code FlashAttentionHelper.cu}), against the exact softmax of the very logits the kernel saw. A test asks it
     * for the reference probability of every key ({@link #probability}), for the lattice distance the stored
     * probabilities may sit from it ({@link #storedProbabilityUlp}) and for the absolute tolerance of an output
     * element ({@link #outputTolerance}), and states no slack of its own.
     *
     * <p><b>Why it is here.</b> {@link MatmulContractionBound#attentionBound} composes a lane's flat
     * {@code vendorExpUlp} with the two contractions' {@code gamma_K} against native's fused kernel. A
     * {@code CUDA_FAST_INTRINSIC} declaration ({@code __expf}: {@code 2 + floor(1.173 |x|)} ULP) grows with its
     * argument, so no flat row figure states it ({@code transcendentalEvaluatorHasRowBound}): the declared figure
     * ({@link TranscendentalUlp.Declared#at}) is carried per key at the argument the kernel passed, and the fold is
     * counted from the kernel's own operation sequence instead of the worst-case order. That is the same
     * composition (declared exponential share plus accumulation length) in the class that already states the
     * attention row's bound and reads {@link TranscendentalUlp}. {@link TranscendentalUlp} reads declarations and
     * compares on a lattice and knows no accumulation length, and would have to import this class to state one.</p>
     *
     * <p><b>The arithmetic.</b> nvcc builds libnd4j with {@code --fmad=false} (CudaConfiguration.cmake), the kernels
     * accumulate in FLOAT32 for every storage type but DOUBLE, and {@code 1 / x}, {@code a * b} and {@code a + b}
     * are correctly rounded, so each is one factor {@code 1 + delta}, {@code |delta| <= u = 2^-24}
     * ({@link MatmulContractionBound#FLOAT_UNIT_ROUNDOFF}). For a row in tiles of {@code tileRows} keys (the
     * kernel's {@code GQA_DECODE_TILE_SIZE_KV}) the kernel does, per tile {@code t}:
     * <ol>
     *   <li>the running maximum moves to {@code M_t}; when it moved, the mass so far is multiplied by
     *       {@code __expf(M_{t-1} - M_t)} (one product; exactly 0 when the move is below {@code -88});</li>
     *   <li>each weight is 0 below a shift of {@code -88}, 1 at the maximum and {@code __expf(s_k - M_t)}
     *       otherwise; the tile's weights are summed by a block reduction with one weight per thread (a warp
     *       shuffle tree, then a tree over the warps), so a weight passes {@code ceil(log2 n_t)} additions of the
     *       {@code n_t} keys of the tile;</li>
     *   <li>the mass becomes {@code rescaledMass + tileSum} (exact for the first tile) and {@code inv = 1 / mass};
     *       the weights are multiplied by {@code inv}; the output so far is multiplied by
     *       {@code rescaledMass * inv} (the running mean); the tile's products {@code weight * v} are summed in key
     *       order and added to it.</li>
     * </ol>
     * The stored probability of a key is its weight against the final maximum times {@code 1 / mass}.</p>
     *
     * <p><b>What is carried.</b> One evaluation of the declared exponential at {@code x} is off by
     * {@code (2 D(x) + 1) u_e} relatively: {@code D(x) = declared.at(|x|)} lattice steps, each at most
     * {@code 2 u_e} of the value ({@code u_e} the unit roundoff of the declaration's dtype), plus the half step by
     * which the declaration's own reference was rounded to that lattice. For key {@code k} at 1-based position
     * {@code i} of tile {@code t} (of {@code N}), with {@code later = N - 1 - t} and {@code moves} the maximum
     * moves after {@code t}:
     * <pre>
     *   chain   = tileExp + moveExp + argument
     *             tileExp, moveExp: the exponential's share at the key's shift to its tile's maximum and at each move
     *             argument: 2 u |s_k - M| when the maximum moved after t -- the kernel's exponent is a chain of float
     *             differences and the reference's is one float difference, which differ by at most this
     *   mass_k  = chain + (ceil(log2 n_t) + [t &gt;= 1] + later + moves) u        the key's path into the final mass
     *   E_m     = sum_j p_j mass_j                         the mass is a sum of positive terms
     *   stored_k = own_k + 2 u + E_m                       own_k: the share at the final shift (none at weight 0 or 1);
     *                                                      2 u: the reciprocal of the mass and the product with it
     *   term_k  = chain + (2 + 2 later + moves) u + E_m + (n_t - max(i, 2) + 2 + [t &gt;= 1] + 2 later) u
     * </pre>
     * {@code stored_k} bounds the stored probability, in lattice steps of the declaration's dtype, by
     * {@code gamma(stored_k) / u_e + 1}: a step is more than {@code u_e} of the value, {@code gamma(T) = T / (1 - T)}
     * folds every second-order product of the {@code 1 + delta} factors, and the {@code + 1} is the half step by which
     * the comparison's reference is rounded plus the half step a count across a binade edge takes from the finer
     * side. {@code term_k} carries the key's term of the output: the same exponentials, argument and mass error, the
     * roundings of its coefficient ({@code 2 + 2 later + moves}: the product with the inverse mass and the inverse's
     * own rounding, then per later tile the running-mean factor, that tile's inverse and, when the maximum moved, the
     * mass product), and the roundings of its place in the accumulation (the product and the key-order additions
     * from position {@code i}, the first of which adds to 0 and is exact; the addition of the blend; per later tile
     * the product with the running-mean factor and the addition). The output tolerance is
     * {@code sum_k p_k |v_k| gamma(term_k)} plus one flushed subnormal of the accumulator.</p>
     *
     * <p><b>What it rests on.</b> One weight per thread, so a block of at least {@code tileRows} threads
     * ({@code getFusedGQADecodeDims}: 256, or 128 under 64 keys); the V the kernel multiplies is the V the caller
     * multiplies ({@code decode(code) * rowScale} is one product in the kernel and in {@code kv_cache_dequantize});
     * every nonzero weight is a normal float, which the constructor checks. The output is bound as a FLOAT value;
     * a narrow output also carries its storage rounding, which this does not state.</p>
     */
    public static final class OnlineSoftmaxBound {
        /** The shift below which native's weight rule gives exactly 0 ({@code kSoftmaxExpDomain} in
         *  OnlineSoftmaxTemplates.h): the exponential is never asked for a shift under {@code -EXP_DOMAIN}. */
        public static final double EXP_DOMAIN = 88.0;
        /** The reciprocal of the mass and the product with it: the roundings between a weight and the probability
         *  the kernel stores. */
        private static final int NORMALISATION_ROUNDINGS = 2;
        /** What a lattice comparison adds to the carried error: the reference is rounded once to the lattice (half
         *  a step) and a step count across a binade edge uses the finer side's step (the other half). */
        private static final double LATTICE_STEP_ALLOWANCE = 1.0;

        private final TranscendentalUlp.Declared exp;
        private final double expUnit;
        private final boolean nan;
        private final double[] probability;
        private final double[] storedRelative;
        private final double[] termRelative;

        private OnlineSoftmaxBound(TranscendentalUlp.Declared exp, double expUnit, boolean nan, double[] probability,
                                   double[] storedRelative, double[] termRelative) {
            this.exp = exp;
            this.expUnit = expUnit;
            this.nan = nan;
            this.probability = probability;
            this.storedRelative = storedRelative;
            this.termRelative = termRelative;
        }

        /**
         * @param logits   the logits the kernel computed (read back from its own logits output)
         * @param offset   the first key of the row in {@code logits}
         * @param rows     the number of keys of the row
         * @param tileRows keys per online-softmax tile of the kernel
         * @param exp      the declared bound of the exponential, at the dtype the probabilities are compared in
         */
        static OnlineSoftmaxBound of(float[] logits, int offset, int rows, int tileRows,
                                     TranscendentalUlp.Declared exp) {
            if (rows < 1 || tileRows < 1 || offset < 0 || offset + rows > logits.length) {
                throw new IllegalArgumentException("online softmax row [" + offset + ", " + (offset + rows) + ") of "
                        + logits.length + " logits in tiles of " + tileRows + " keys");
            }
            if (exp.dtype != DataType.HALF && exp.dtype != DataType.BFLOAT16 && exp.dtype != DataType.FLOAT) {
                throw new IllegalArgumentException(exp + ": the online softmax's exponential is a FLOAT32 intrinsic "
                        + "whose result is stored as HALF, BFLOAT16 or FLOAT; native evaluates DOUBLE through its "
                        + "libm");
            }
            final double expUnit = unitRoundoff(exp.dtype);
            final double[] probability = new double[rows];
            final double[] storedRelative = new double[rows];
            final double[] termRelative = new double[rows];
            int nanCount = 0;
            for (int k = 0; k < rows; k++) {
                if (Float.isNaN(logits[offset + k])) {
                    nanCount++;
                }
            }
            if (nanCount == rows) {
                for (int k = 0; k < rows; k++) {
                    probability[k] = Double.NaN;
                }
                return new OnlineSoftmaxBound(exp, expUnit, true, probability, storedRelative, termRelative);
            }
            if (nanCount != 0) {
                throw new IllegalArgumentException("a row mixes NaN and finite logits: the kernel's result for it "
                        + "depends on the order its maximum folds in");
            }

            final int tiles = (rows + tileRows - 1) / tileRows;
            final float[] frameMax = new float[tiles];
            float running = Float.NEGATIVE_INFINITY;
            for (int t = 0; t < tiles; t++) {
                final int end = Math.min(rows, (t + 1) * tileRows);
                for (int k = t * tileRows; k < end; k++) {
                    running = Math.max(running, logits[offset + k]);
                }
                frameMax[t] = running;
            }
            final float rowMax = frameMax[tiles - 1];

            // The weight rule against the final maximum: the reference probabilities and the share of the
            // exponential each stored probability carries on its own.
            final double[] weight = new double[rows];
            final double[] ownRelative = new double[rows];
            double mass = 0.0;
            for (int k = 0; k < rows; k++) {
                final float score = logits[offset + k];
                final float shift = score - rowMax;
                if (score == Float.NEGATIVE_INFINITY || shift < -EXP_DOMAIN) {
                    weight[k] = 0.0;
                } else if (score == rowMax) {
                    weight[k] = 1.0;
                } else {
                    weight[k] = StrictMath.exp((double) shift);
                    ownRelative[k] = expShare(exp, expUnit, shift);
                }
                mass += weight[k];
            }
            if (!(mass > 0.0)) {
                // Every key is masked: the kernel's inverse mass is 0 and the row outputs zeros, exactly.
                return new OnlineSoftmaxBound(exp, expUnit, false, probability, storedRelative, termRelative);
            }
            for (int k = 0; k < rows; k++) {
                probability[k] = weight[k] / mass;
                if (probability[k] > 0.0 && probability[k] < Float.MIN_NORMAL) {
                    throw new IllegalArgumentException("key " + k + " weighs " + probability[k] + ", below FLOAT's "
                            + "smallest normal value: the carried relative error does not state a subnormal's step");
                }
            }

            // A move of the running maximum after a tile rescales the mass of every earlier tile.
            final boolean[] moved = new boolean[tiles];
            final float[] moveShift = new float[tiles];
            for (int t = 1; t < tiles; t++) {
                moved[t] = frameMax[t] != frameMax[t - 1] && frameMax[t - 1] != Float.NEGATIVE_INFINITY;
                if (moved[t]) {
                    moveShift[t] = frameMax[t - 1] - frameMax[t];
                }
            }

            final double u = FLOAT_UNIT_ROUNDOFF;
            final double[] massRelative = new double[rows];
            final double[] coefficientRelative = new double[rows];
            final double[] accumulationRoundings = new double[rows];
            for (int k = 0; k < rows; k++) {
                if (!(probability[k] > 0.0)) {
                    continue;
                }
                final float score = logits[offset + k];
                final int tile = k / tileRows;
                final int tileLength = Math.min(rows, (tile + 1) * tileRows) - tile * tileRows;
                final int position = k - tile * tileRows + 1;
                final int later = tiles - 1 - tile;
                double chain = score == frameMax[tile] ? 0.0 : expShare(exp, expUnit, score - frameMax[tile]);
                int moves = 0;
                for (int t = tile + 1; t < tiles; t++) {
                    if (moved[t]) {
                        moves++;
                        chain += expShare(exp, expUnit, moveShift[t]);
                    }
                }
                if (moves > 0) {
                    chain += 2.0 * u * Math.abs((double) score - (double) rowMax);
                }
                final int blend = tile >= 1 ? 1 : 0;
                massRelative[k] = chain + (ceilLog2(tileLength) + blend + later + moves) * u;
                coefficientRelative[k] = chain + (2 + 2 * later + moves) * u;
                accumulationRoundings[k] = (tileLength - Math.max(position, 2) + 2) + blend + 2 * later;
            }
            double massError = 0.0;
            for (int k = 0; k < rows; k++) {
                massError += probability[k] * massRelative[k];
            }
            for (int k = 0; k < rows; k++) {
                storedRelative[k] = ownRelative[k] + NORMALISATION_ROUNDINGS * u + massError;
                termRelative[k] = coefficientRelative[k] + massError + accumulationRoundings[k] * u;
            }
            return new OnlineSoftmaxBound(exp, expUnit, false, probability, storedRelative, termRelative);
        }

        /** The relative error of one evaluation of the declared exponential at {@code argument}. */
        private static double expShare(TranscendentalUlp.Declared exp, double expUnit, float argument) {
            return (2.0 * exp.at(Math.abs((double) argument)) + 1.0) * expUnit;
        }

        /** {@code T / (1 - T)}: a relative error of {@code T} in every factor's worst direction, second order
         *  included. */
        private static double gamma(double relative) {
            if (!(relative < 1.0)) {
                throw new IllegalArgumentException("the carried relative error " + relative + " reaches 1: the "
                        + "declared bound is too wide for this dtype to state a probability");
            }
            return relative / (1.0 - relative);
        }

        /** True when every logit of the row is NaN: its probabilities and outputs are NaN and must match exactly. */
        public boolean isNan() {
            return nan;
        }

        /** The number of keys of the row. */
        public int rows() {
            return probability.length;
        }

        /** The reference probability of {@code key}: the exact softmax, in double, of the row's logits under the
         *  kernel's weight rule (NaN for a NaN row). */
        public double probability(int key) {
            return probability[key];
        }

        /** The most lattice steps of the declaration's dtype the probability the kernel stores for {@code key} may sit
         *  from {@link #probability} rounded once to that lattice; 0 for a NaN row, which must match exactly. */
        public double storedProbabilityUlp(int key) {
            if (nan) {
                return 0.0;
            }
            return gamma(storedRelative[key]) / expUnit + LATTICE_STEP_ALLOWANCE;
        }

        /**
         * The absolute tolerance of the attention output element {@code sum_k p_k value(k)} the kernel stores as
         * FLOAT, where {@code value(k)} is the V element key {@code k} contributes: {@code sum_k p_k |v_k|
         * gamma(term_k)} plus one flushed subnormal of the accumulator (the floor
         * {@link MatmulContractionBound#boundFromMagnitude} states). 0 for a NaN row, whose output must be NaN.
         */
        public double outputTolerance(IntToDoubleFunction value) {
            if (exp.dtype != DataType.FLOAT) {
                throw new IllegalStateException(exp + ": the output bound is stated for the FLOAT result of the "
                        + "kernel; a narrow output also carries its storage rounding");
            }
            if (nan) {
                return 0.0;
            }
            double tolerance = Float.MIN_NORMAL;
            for (int k = 0; k < probability.length; k++) {
                if (probability[k] > 0.0) {
                    tolerance += probability[k] * Math.abs(value.applyAsDouble(k)) * gamma(termRelative[k]);
                }
            }
            return tolerance;
        }
    }

    /**
     * The {@link OnlineSoftmaxBound} of the softmax row {@code logits[offset, offset + rows)} that a kernel with
     * online-softmax tiles of {@code tileRows} keys evaluated with the exponential {@code exp} declares.
     */
    public static OnlineSoftmaxBound onlineSoftmaxBound(float[] logits, int offset, int rows, int tileRows,
                                                        TranscendentalUlp.Declared exp) {
        return OnlineSoftmaxBound.of(logits, offset, rows, tileRows, exp);
    }

    /** {@code ceil(log2 n)}: the depth of the balanced tree that adds {@code n} terms. */
    private static int ceilLog2(int n) {
        return n <= 1 ? 0 : 32 - Integer.numberOfLeadingZeros(n - 1);
    }

    /**
     * {@code actual} agrees with the native {@code expected} within {@code bound} at every finite
     * element, and exactly on every NaN and infinity. Compared in DOUBLE, which holds every
     * storage type exactly.
     */
    public static void assertWithin(String context, INDArray expected, INDArray actual, INDArray bound) {
        assertWithin(context, expected, actual, bound, null);
    }

    /** {@code actual} agrees with the native {@code expected} under a contraction's {@link
     *  Tolerance}: its bound, with ADR-0141's case (3) at the elements its overflow mask flags. */
    public static void assertWithin(String context, INDArray expected, INDArray actual, Tolerance tolerance) {
        assertWithin(context, expected, actual, tolerance.bound(), tolerance.overflowMask());
    }

    /**
     * {@link #assertWithin(String, INDArray, INDArray, INDArray)}, except at every element where
     * {@code overflowMask} is {@code true} (ADR-0141's case (3), {@link Tolerance}): there,
     * {@code +inf}/{@code -inf}/{@code NaN} on EITHER side is accepted unconditionally (the
     * summation order decides it), and a finite {@code actual} still has to satisfy the ordinary
     * {@code bound} even when {@code expected} itself landed non-finite (a different, equally
     * legitimate order that happened not to overflow). {@code overflowMask == null} (or an
     * element's own entry {@code false}) keeps the original unconditional
     * exact-NaN/Inf-match-or-bound rule at that element, unweakened -- {@link Tolerance}'s javadoc
     * explains why every OTHER case already needs it.
     */
    public static void assertWithin(String context, INDArray expected, INDArray actual, INDArray bound,
                                     boolean[] overflowMask) {
        assertWithin(context, expected, actual, bound, overflowMask, "native", i -> "");
    }

    /**
     * {@link #assertWithin(String, INDArray, INDArray, INDArray, boolean[])}; {@code expectedLabel}
     * names what {@code expected} is in the report ("native" by default), and {@code elementSuffix}
     * appends per-element context to each reported mismatch (index into the c-order elements).
     */
    public static void assertWithin(String context, INDArray expected, INDArray actual, INDArray bound,
                                     boolean[] overflowMask, String expectedLabel,
                                     IntFunction<String> elementSuffix) {
        double[] e = expected.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        double[] a = actual.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        double[] b = bound.dup('c').data().asDouble();
        assertEquals(e.length, a.length, context + ": element count");
        assertEquals(e.length, b.length, context + ": bound element count");
        if (overflowMask != null) assertEquals(e.length, overflowMask.length, context + ": overflow mask element count");
        int mismatches = 0;
        StringBuilder report = new StringBuilder();
        for (int i = 0; i < e.length; i++) {
            boolean agrees;
            boolean permitNonfinite = overflowMask != null && overflowMask[i];
            final ElementParity parity = specialValueParity(e[i], a[i]);
            if (permitNonfinite) {
                if (Double.isNaN(a[i]) || Double.isInfinite(a[i]) || Double.isNaN(e[i]) || Double.isInfinite(e[i])) {
                    agrees = true;
                } else {
                    // An exact match satisfies any bound, including a NaN one (alpha == 0 times an
                    // Inf operand magnitude); a nonzero difference against a NaN bound still fails.
                    agrees = e[i] == a[i] || Math.abs(e[i] - a[i]) <= b[i];
                }
            } else if (parity != ElementParity.FINITE) {
                agrees = parity == ElementParity.AGREE;
            } else {
                agrees = e[i] == a[i] || Math.abs(e[i] - a[i]) <= b[i];
            }
            if (!agrees && mismatches++ < REPORTED_MISMATCHES) {
                report.append("\n  [").append(i).append("] ").append(expectedLabel).append('=').append(e[i])
                        .append(" compiled=").append(a[i])
                        .append(" |diff|=").append(Math.abs(e[i] - a[i])).append(" bound=").append(b[i])
                        .append(permitNonfinite ? " (case3: reassociation-overflow permitted)" : "")
                        .append(elementSuffix.apply(i));
            }
        }
        if (mismatches > 0) {
            fail(context + ": " + mismatches + "/" + e.length + " elements outside the CONTRACT bound "
                    + "(exact on NaN and infinity):" + report);
        }
    }
}
