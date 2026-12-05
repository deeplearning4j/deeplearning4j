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

package org.nd4j.autodiff.samediff.serde;



import org.eclipse.deeplearning4j.nd4j.linalg.api.ops.random.impl.GammaDistribution;
import org.eclipse.deeplearning4j.nd4j.linalg.api.ops.random.impl.PoissonDistribution;
import org.nd4j.linalg.api.ops.Op;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastAMax;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastAMin;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastAddOp;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastCopyOp;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastDivOp;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastLogicalAnd;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastLogicalOr;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastLogicalXor;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastMax;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastMin;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastMulOp;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastRDivOp;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastRSubOp;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastSubOp;
import org.nd4j.linalg.api.ops.impl.broadcast.bool.BroadcastAnd;
import org.nd4j.linalg.api.ops.impl.broadcast.bool.BroadcastEpsilonEquals;
import org.nd4j.linalg.api.ops.impl.broadcast.bool.BroadcastEqualTo;
import org.nd4j.linalg.api.ops.impl.broadcast.bool.BroadcastGreaterThan;
import org.nd4j.linalg.api.ops.impl.broadcast.bool.BroadcastGreaterThanOrEqual;
import org.nd4j.linalg.api.ops.impl.broadcast.bool.BroadcastLessThan;
import org.nd4j.linalg.api.ops.impl.broadcast.bool.BroadcastLessThanOrEqual;
import org.nd4j.linalg.api.ops.impl.broadcast.bool.BroadcastMatchCondition;
import org.nd4j.linalg.api.ops.impl.broadcast.bool.BroadcastNot;
import org.nd4j.linalg.api.ops.impl.broadcast.bool.BroadcastNotEqual;
import org.nd4j.linalg.api.ops.impl.broadcast.bool.BroadcastOr;
import org.nd4j.linalg.api.ops.impl.broadcast.bool.BroadcastXor;
import org.nd4j.linalg.api.ops.impl.indexaccum.*;
import org.nd4j.linalg.api.ops.impl.reduce.bool.All;
import org.nd4j.linalg.api.ops.impl.reduce.bool.Any;
import org.nd4j.linalg.api.ops.impl.reduce.bool.IsInf;
import org.nd4j.linalg.api.ops.impl.reduce.bool.IsNaN;
import org.nd4j.linalg.api.ops.impl.reduce.bool.ReduceIsFinite;
import org.nd4j.linalg.api.ops.impl.reduce.bool.ReduceIsInfOrNan;
import org.nd4j.linalg.api.ops.impl.reduce.bool.ReduceIsNegative;
import org.nd4j.linalg.api.ops.impl.reduce.bool.ReduceIsPositive;
import org.nd4j.linalg.api.ops.impl.reduce.custom.LogSumExp;
import org.nd4j.linalg.api.ops.impl.reduce.floating.*;
import org.nd4j.linalg.api.ops.impl.reduce.longer.CountNonZero;
import org.nd4j.linalg.api.ops.impl.reduce.longer.CountZero;
import org.nd4j.linalg.api.ops.impl.reduce.longer.MatchCondition;
import org.nd4j.linalg.api.ops.impl.reduce.same.AMax;
import org.nd4j.linalg.api.ops.impl.reduce.same.AMin;
import org.nd4j.linalg.api.ops.impl.reduce.same.*;
import org.nd4j.linalg.api.ops.impl.reduce.same.Max;
import org.nd4j.linalg.api.ops.impl.reduce.same.Min;
import org.nd4j.linalg.api.ops.impl.reduce3.*;
import org.nd4j.linalg.api.ops.impl.scalar.*;
import org.nd4j.linalg.api.ops.impl.scalar.Pow;
import org.nd4j.linalg.api.ops.impl.scalar.comparison.*;
import org.nd4j.linalg.api.ops.impl.summarystats.StandardDeviation;
import org.nd4j.linalg.api.ops.impl.summarystats.Variance;
import org.nd4j.linalg.api.ops.impl.transforms.any.Assign;
import org.nd4j.linalg.api.ops.impl.transforms.bool.IsInfOrNan;
import org.nd4j.linalg.api.ops.impl.transforms.bool.IsNegative;
import org.nd4j.linalg.api.ops.impl.transforms.bool.IsPositive;
import org.nd4j.linalg.api.ops.impl.transforms.comparison.*;
import org.nd4j.linalg.api.ops.impl.transforms.custom.*;
import org.nd4j.linalg.api.ops.impl.transforms.floating.RSqrt;
import org.nd4j.linalg.api.ops.impl.transforms.floating.Sqrt;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.*;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.BinaryMinimalRelativeError;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.BinaryRelativeError;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.RelativeError;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.Set;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.*;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.bool.And;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.bool.Not;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.bool.Or;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.bool.PairwiseEqualTo;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.bool.PairwiseGreaterThan;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.bool.PairwiseGreaterThanOrEqual;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.bool.PairwiseLessThan;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.bool.PairwiseLessThanOrEqual;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.bool.PairwiseMatchCondition;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.bool.PairwiseNot;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.bool.PairwiseNotEqualTo;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.bool.Xor;
import org.nd4j.linalg.api.ops.impl.transforms.same.*;
import org.nd4j.linalg.api.ops.impl.transforms.strict.*;
import org.nd4j.linalg.api.ops.impl.transforms.strict.TanhDerivative;
import org.nd4j.linalg.api.ops.random.impl.*;

public class LegacyOpMapper {

    private LegacyOpMapper() {

    }

    public static Class<?> getLegacyOpClassForId(Op.Type opType, int opNum) {
        return getLegacyOpClassForId(opType, opNum, -1);
    }

    /**
     * @param numInputs the node's input count, or -1 when unknown. A TRANSFORM_SAME op with a second
     *                  operand executes as a native pairwise transform and carries its
     *                  PAIRWISE_TRANSFORM_OPS number, which overlaps the unary TRANSFORM_SAME_OPS numbers
     *                  (CopyOp 1 vs Sign 1, Max 7 vs OneMinus 7, CompareAndReplace 13 vs CompareAndSet 13).
     */
    public static Class<?> getLegacyOpClassForId(Op.Type opType, int opNum, int numInputs) {
        switch (opType) {
            case SCALAR:
                return scalarOpClass(opNum);
            case SCALAR_BOOL:
                return scalarBoolOpClass(opNum);
            case TRANSFORM_SAME:
                if (numInputs >= 2) {
                    return pairwiseTransformSameOpClass(opNum);
                }
                if (numInputs < 0) {
                    try {
                        return transformSameOpClass(opNum);
                    } catch (UnsupportedOperationException unary) {
                        return pairwiseTransformSameOpClass(opNum);
                    }
                }
                return transformSameOpClass(opNum);
            case TRANSFORM_STRICT:
                return transformStrictOpClass(opNum);
            case PAIRWISE:
                return pairwiseOpClass(opNum);
            case PAIRWISE_BOOL:
                return pairwiseBoolOpClass(opNum);
            case BROADCAST:
                return broadcastOpClass(opNum);
            case BROADCAST_BOOL:
                return broadcastBoolOpClass(opNum);
            case REDUCE_FLOAT:
                return reduceFloatOpClass(opNum);
            case REDUCE_BOOL:
                return reduceBoolOpClass(opNum);
            case REDUCE_SAME:
                return reduceSameOpClass(opNum);
            case REDUCE_LONG:
                return reduceLongOpClass(opNum);
            case INDEXREDUCE:
                return indexReduceClass(opNum);
            case REDUCE3:
                return reduce3OpClass(opNum);
            case RANDOM:
                return randomOpClass(opNum);
            case VARIANCE:  //Intentional fall-through
            case SUMMARYSTATS:
                return varianceOpClass(opNum);
            case TRANSFORM_BOOL:
                return transformBoolOpClass(opNum);
            case TRANSFORM_ANY:
                return transformAnyOpClass(opNum);
            case TRANSFORM_FLOAT:
                return transformFloatingOpClass(opNum);

            case SPECIAL:
            case GRID:
            case META:
            case CUSTOM:
            case GRADIENT:
            case CONDITIONAL:
            case LOOP:
            case LOOP_COND:
            case RETURN:
            case UDF:
            default:
                throw new UnsupportedOperationException("Unable to map op " + opNum + " of type " + opType);
        }
    }



    public static Class<?> broadcastOpClass(int opNum) {
        // 0-6 must be the BaseBroadcastOp classes that serialize as (BROADCAST, n); the same-named
        // pairwise arithmetic classes are custom ops and would not deserialize as a broadcast.
        switch (opNum) {
            case 0:
                return BroadcastAddOp.class;
            case 1:
                return BroadcastSubOp.class;
            case 2:
                return BroadcastMulOp.class;
            case 3:
                return BroadcastDivOp.class;
            case 4:
                return BroadcastRDivOp.class;
            case 5:
                return BroadcastRSubOp.class;
            case 6:
                return BroadcastCopyOp.class;
            case 7:
                return EqualTo.class;
            case 8:
                return GreaterThan.class;
            case 9:
                return GreaterThanOrEqual.class;
            case 10:
                return LessThan.class;
            case 11:
                return LessThanOrEqual.class;
            case 12:
                return NotEqualTo.class;
            case 13:
                return BroadcastMin.class;
            case 14:
                return BroadcastMax.class;
            case 15:
                return BroadcastAMin.class;
            case 16:
                return BroadcastAMax.class;
            case 17:
                return SquaredDifferenceOp.class;
            case 18:
                return FloorModOp.class;
            case 19:
                return FloorDivOp.class;
            case 23:
                return TruncateDivOp.class;
            case 24:;
                return And.class;
            case 25:
                return Or.class;
            case 26:
                throw new UnsupportedOperationException("OldATan2 (op number " + opNum + ") is no longer supported.");
            // BROADCAST_OPS 27/28/30 are the legacy LogicalOr/LogicalXor/LogicalAnd functors (z in x's
            // type), never the BOOL-only declarable boolean_or/boolean_xor/boolean_and ops.
            case 27:
                return BroadcastLogicalOr.class;
            case 28:
                return BroadcastLogicalXor.class;
            case 29:
                return Not.class;
            case 30:
                return BroadcastLogicalAnd.class;
            case 20:    //RMod
            case 21:    //SafeDivide
            case 22:    //ModOp
            default:
                throw new UnsupportedOperationException("No known broadcast op for op number: " + opNum);
        }
    }

    /**
     * BROADCAST_BOOL_OPS (libnd4j/include/loops/legacy_ops.h:30-32) numbers opNum identically to
     * SCALAR_BOOL_OPS/PAIRWISE_BOOL_OPS (same (opNum, name) pairs), and the broadcast family has its
     * own dedicated Java classes -- {@link org.nd4j.linalg.api.ops.BaseBroadcastBoolOp} subclasses
     * under {@code org.nd4j.linalg.api.ops.impl.broadcast.bool} -- distinct from the scalar/pairwise
     * comparison classes, because {@link org.nd4j.linalg.api.ops.executioner.OpExecutioner}
     * dispatches on {@code op.getOpType()} (see {@code NativeOpExecutioner.execBroadcastBool}). All
     * 12 opNums are now resolved: 0,1,2,4,6,11 reuse the pre-existing dedicated classes; 3
     * (Epsilon), 5 (MatchCondition), 7 (And), 8 (Or), 9 (Xor), 10 (Not) resolve to {@link
     * BroadcastEpsilonEquals}, {@link BroadcastMatchCondition}, {@link BroadcastAnd}, {@link
     * BroadcastOr}, {@link BroadcastXor}, {@link BroadcastNot} respectively -- new classes added
     * because the native {@code DISPATCH_BY_OPNUM_TT(..., BROADCAST_BOOL_OPS)} switch in
     * {@code libnd4j/include/loops/cpu/broadcasting_bool.hpp} (mirrored in the CUDA
     * {@code broadcasting_bool.cu}) expands over all 12 entries unconditionally, and the JNI-exported
     * {@code execBroadcastBool(extraPointers, opNum, ...)} is a raw {@code int opNum} passthrough,
     * so all 6 were already natively reachable with no Java class to resolve them. Similarly-named
     * classes exist for 3/7/8/9 in sibling packages ({@code
     * org.nd4j.linalg.api.ops.impl.transforms.comparison.Eps} for 3, {@code
     * org.nd4j.linalg.api.ops.impl.transforms.pairwise.bool.{And,Or,Xor}} for 7/8/9, used by {@link
     * #pairwiseBoolOpClass}), but each one's own {@code opType()} override returns {@code
     * Type.PAIRWISE_BOOL}, not {@code Type.BROADCAST_BOOL} -- reusing them here would be the exact
     * same numbering-coincidence error this file's own {@code broadcastOpClass} javadoc already
     * warns against (same opNum, unrelated op in a sibling family's own numbering), confirmed by
     * reading {@code Eps.java} directly rather than assumed from the name. No class anywhere else
     * declares {@code opType() == Type.BROADCAST_BOOL} for opNums 5 (MatchCondition) or 10 (Not).
     */
    public static Class<?> broadcastBoolOpClass(int opNum) {
        switch (opNum) {
            case 0:
                return BroadcastEqualTo.class;
            case 1:
                return BroadcastGreaterThan.class;
            case 2:
                return BroadcastLessThan.class;
            case 3:
                return BroadcastEpsilonEquals.class;
            case 4:
                return BroadcastGreaterThanOrEqual.class;
            case 5:
                return BroadcastMatchCondition.class;
            case 6:
                return BroadcastNotEqual.class;
            case 7:
                return BroadcastAnd.class;
            case 8:
                return BroadcastOr.class;
            case 9:
                return BroadcastXor.class;
            case 10:
                return BroadcastNot.class;
            case 11:
                return BroadcastLessThanOrEqual.class;
            default:
                throw new UnsupportedOperationException("No known broadcast bool op for op number: " + opNum);
        }
    }

    public static Class<?> transformSameOpClass(int opNum) {
        switch (opNum){
            case 0:
                return Abs.class;
            case 1:
                return Sign.class;
            case 3:
                return Negative.class;
            case 4:
                return Round.class;
            case 5:
                return TimesOneMinus.class;
            case 6:
                return Cube.class;
            case 7:
                return OneMinus.class;
            case 8:
                return org.nd4j.linalg.api.ops.impl.transforms.same.Min.class;
            case 11:
                return Reciprocal.class;
            case 12:
                return Square.class;
            case 13:
                return CompareAndSet.class;
            case 15:
                return FModOp.class;
            case 17:
                return Ceil.class;
            case 18:
                return Floor.class;
            case 20:
                throw new UnsupportedOperationException("OldReverse (op number " + opNum + ") is no longer supported.");
            default:
                throw new UnsupportedOperationException("No known transform same op for op number: " + opNum);
        }
    }

    /**
     * TRANSFORM_SAME classes that take a second operand; their opNum indexes PAIRWISE_TRANSFORM_OPS.
     */
    public static Class<?> pairwiseTransformSameOpClass(int opNum) {
        switch (opNum) {
            case 1:
                return CopyOp.class;
            case 7:
                return org.nd4j.linalg.api.ops.impl.transforms.same.Max.class;
            case 8:
                return org.nd4j.linalg.api.ops.impl.transforms.same.Min.class;
            case 10:
                return Axpy.class;
            case 12:
                return CompareAndSet.class;
            case 13:
                return CompareAndReplace.class;
            case 15:
                return FModOp.class;
            case 24:
                return RelativeError.class;
            case 25:
                return BinaryRelativeError.class;
            case 26:
                return BinaryMinimalRelativeError.class;
            case 27:
                return LogicalOrPairwise.class;
            case 28:
                return LogicalXorPairwise.class;
            case 30:
                return LogicalAndPairwise.class;
            case 34:
                return org.nd4j.linalg.api.ops.impl.transforms.same.AMax.class;
            case 35:
                return org.nd4j.linalg.api.ops.impl.transforms.same.AMin.class;
            default:
                throw new UnsupportedOperationException("No known pairwise transform same op for op number: " + opNum);
        }
    }

    /**
     * Resolves a native {@code PAIRWISE_TRANSFORM_OPS} number (libnd4j/include/loops/legacy_ops.h) to the
     * Java class that runs that kernel, across every pairwise-capable Java family. A class qualifies only
     * when its own {@code opNum()} equals the native PAIRWISE number it runs: the TRANSFORM_SAME classes
     * of {@link #pairwiseTransformSameOpClass} plus the two TRANSFORM_ANY classes {@link PowPairwise}
     * (own 4 = native Pow) and {@link RemainderOp} (own 14 = native Remainder).
     * <p>
     * {@link #transformAnyOpClass} is deliberately not consulted as a whole: its own numbering is
     * TRANSFORM_ANY's, so its 0 ({@link Assign}) is native pairwise Add, not Assign, and aliasing by
     * number would silently run the wrong kernel.
     *
     * @throws UnsupportedOperationException when no Java class runs the native pairwise number
     */
    public static Class<?> pairwiseTransformOpClass(int opNum) {
        switch (opNum) {
            case 4:
                return PowPairwise.class;
            case 14:
                return RemainderOp.class;
            default:
                return pairwiseTransformSameOpClass(opNum);
        }
    }

    public static Class<?> transformStrictOpClass(int opNum){
        switch (opNum){
            case 0:
                return Abs.class;
            case 2:
                return LogSoftMax.class;
            case 4:
                return TanhDerivative.class;
            case 5:
                return HardTanhDerivative.class;
            case 6:
                return org.nd4j.linalg.api.ops.impl.transforms.strict.SigmoidDerivative.class;
            case 7:
                return SoftSignDerivative.class;
            case 8:
                return TanDerivative.class;
            case 9:
                return SELUDerivative.class;
            case 10:
                return HardSigmoidDerivative.class;
            case 11:
                return RationalTanhDerivative.class;
            case 12:
                return RectifiedTanhDerivative.class;
            case 13:
                return SwishDerivative.class;
            case 19:
                return Stabilize.class;
            case 21:
                return CubeDerivative.class;
            case 22:
                return Cos.class;
            case 23:
                return Exp.class;
            case 24:
                return Log.class;
            case 25:
                return SetRange.class;
            case 26:
                return Sigmoid.class;
            case 27:
                return Sin.class;
            case 28:
                return SoftPlus.class;
            case 29:
                return Tanh.class;
            case 30:
                return ACos.class;
            case 31:
                return ASin.class;
            case 32:
                return ATan.class;
            case 33:
                return HardTanh.class;
            case 34:
                return SoftSign.class;
            case 35:
                return ELU.class;
            case 36:
                return HardSigmoid.class;
            case 37:
                return RationalTanh.class;
            case 38:
                return RectifiedTanh.class;
            case 39:
                return Sinh.class;
            case 40:
                return Cosh.class;
            case 41:
                return Tan.class;
            case 42:
                return SELU.class;
            case 43:
                return Swish.class;
            case 44:
                return Log1p.class;
            case 45:
                return Erf.class;
            case 46:
                return ACosh.class;
            case 47:
                return ASinh.class;
            case 48:
                return Rint.class;
            case 49:
                return LogSigmoid.class;
            case 50:
                return Erfc.class;
            case 51:
                return Expm1.class;
            case 52:
                return ATanh.class;
            case 53:
                return GELU.class;
            case 54:
                return GELUDerivative.class;
            case 55:
                return PreciseGELU.class;
            case 56:
                return PreciseGELUDerivative.class;
            case 57:
                return Mish.class;
            case 58:
                return MishDerivative.class;
            default:
                throw new UnsupportedOperationException("No known transform strict op for op number: " + opNum);
        }
    }

    public static Class<?> scalarOpClass(int opNum){
        switch (opNum){
            case 0:
                return ScalarAdd.class;
            case 1:
                return ScalarSubtraction.class;
            case 2:
                return ScalarMultiplication.class;
            case 3:
                return ScalarDivision.class;
            case 4:
                return ScalarReverseDivision.class;
            case 5:
                return ScalarReverseSubtraction.class;
            case 6:
                return ScalarMax.class;
            case 7:
                return ScalarLessThan.class;
            case 8:
                return ScalarGreaterThan.class;
            case 9:
                return ScalarEquals.class;
            case 10:
                return ScalarLessThanOrEqual.class;
            case 11:
                return ScalarNotEquals.class;
            case 13:
                return ScalarMin.class;
            case 14:
                return ScalarSet.class;
            case 16:
                return ScalarGreaterThanOrEqual.class;
            case 17:
                return ScalarRemainder.class;
            case 18:
                return ScalarFMod.class;
            case 24:
                return ScalarAMax.class;
            case 25:
                return ScalarAMin.class;
            case 27:
                return ScalarLogicalOr.class;
            case 28:
                return ScalarLogicalXor.class;
            case 30:
                return ScalarLogicalAnd.class;
            case 31:
                return Pow.class;
            case 32:
                return PowDerivative.class;
            case 33:
                return ScalarCompareAndSet.class;
            case 35:
                return LeakyReLU.class;
            case 36:
                return LeakyReLUDerivative.class;
            case 37:
                return ReplaceNans.class;
            case 38:
                return LogX.class;
            case 39:
                return RectifiedLinear.class;
            case 40:
                return Relu6.class;
            case 41:
                return Step.class;
            default:
                throw new UnsupportedOperationException("No known scalar op for op number: " + opNum);
        }
    }

    public static Class<?> scalarBoolOpClass(int opNum){
        switch (opNum){
            case 0:
                return ScalarEquals.class;
            case 1:
                return ScalarGreaterThan.class;
            case 2:
                return ScalarLessThan.class;
            case 3:
                return ScalarEps.class;
            case 4:
                return ScalarGreaterThanOrEqual.class;
            case 5:
                // Native SCALAR_BOOL MatchCondition: resolved by ScalarMatchCondition, same
                // DISPATCH_BY_OPNUM_TT(..., SCALAR_BOOL_OPS)/execScalarBool opNum-unrestricted
                // reachability proof as broadcastBoolOpClass's case 5. Distinct from the unrelated
                // REDUCE_LONG MatchCondition.
                return ScalarMatchCondition.class;
            case 6:
                return ScalarNotEquals.class;
            case 7:
                return ScalarAnd.class;
            case 8:
                return ScalarOr.class;
            case 9:
                return ScalarXor.class;
            case 10:
                return ScalarNot.class;
            case 11:
                return ScalarLessThanOrEqual.class;
            default:
                throw new UnsupportedOperationException("No known scalar bool op for op number: " + opNum);
        }
    }

    public static Class<?> reduce3OpClass(int opNum){
        switch (opNum){
            case 0:
                return ManhattanDistance.class;
            case 1:
                return EuclideanDistance.class;
            case 2:
                return CosineSimilarity.class;
            case 3:
                return Dot.class;
            case 4:
                return EqualsWithEps.class;
            case 5:
                return CosineDistance.class;
            case 6:
                return JaccardDistance.class;
            case 7:
                return HammingDistance.class;
            default:
                throw new UnsupportedOperationException("No known reduce3 op for op number: " + opNum);
        }
    }

    public static Class<?> reduceFloatOpClass(int opNum){
        switch (opNum) {
            case 0:
                return Mean.class;
            case 1:
                return AMean.class;
            case 2:
                return Norm1.class;
            case 3:
                return Norm2.class;
            case 4:
                return NormMax.class;
            case 5:
                return NormFrobenius.class;
            case 6:
                return NormP.class;
            case 7:
                return SquaredNorm.class;
            case 8:
                return Entropy.class;
            case 9:
                return LogEntropy.class;
            case 10:
                return ShannonEntropy.class;
            case 11:
                return LogSumExp.class;
            default:
                throw new UnsupportedOperationException("No known reduce float op for op number: " + opNum);
        }
    }

    public static Class<?> reduceSameOpClass(int opNum){
        switch (opNum) {
            case 0:
                return Sum.class;
            case 1:
                return Max.class;
            case 2:
                return Min.class;
            case 3:
                return Prod.class;
            case 4:
                return ASum.class;
            case 5:
                return AMax.class;
            case 6:
                return AMin.class;
            default:
                throw new UnsupportedOperationException("No known reduce same op for op number: " + opNum);
        }
    }

    public static Class<?> reduceLongOpClass(int opNum){
        switch (opNum){
            case 0:
                return CountNonZero.class;
            case 1:
                return CountZero.class;
            case 2:
                return MatchCondition.class;
            default:
                throw new UnsupportedOperationException("No known reduce long op for op number: " + opNum);
        }
    }

    /**
     * REDUCE_BOOL_OPS (libnd4j/include/loops/legacy_ops.h:132-133): native {@code
     * DISPATCH_BY_OPNUM_TT(..., REDUCE_BOOL_OPS)} (libnd4j/include/loops/cpu/reduce/
     * reduce_bool.hpp) expands unconditionally and the JNI-exported {@code execReduceBool}/{@code
     * execReduceBool2} are opNum-unrestricted. Opnums 2 (IsFinite), 3 (IsInfOrNan), 6 (IsPositive),
     * 7 (IsNegative) had no Java class. Resolved by {@link ReduceIsFinite}, {@link
     * ReduceIsInfOrNan}, {@link ReduceIsPositive}, {@link ReduceIsNegative} (package {@code
     * org.nd4j.linalg.api.ops.impl.reduce.bool}) -- named with a {@code Reduce} prefix, not the
     * bare native names, because the unrelated unary TRANSFORM_BOOL classes added alongside them
     * ({@link IsInfOrNan}, {@link IsPositive}, {@link IsNegative}, see {@link
     * #transformBoolOpClass}) already claim those exact simple names in this file's import block.
     */
    public static Class<?> reduceBoolOpClass(int opNum){
        switch (opNum){
            case 0:
                return Any.class;
            case 1:
                return All.class;
            case 2:
                return ReduceIsFinite.class;
            case 3:
                return ReduceIsInfOrNan.class;
            case 4:
                return IsNaN.class;
            case 5:
                return IsInf.class;
            case 6:
                return ReduceIsPositive.class;
            case 7:
                return ReduceIsNegative.class;
            default:
                throw new UnsupportedOperationException("No known reduce bool op for op number: " + opNum);
        }
    }

    public static Class<?> randomOpClass(int opNum){
        switch (opNum){
            case 0:
                return UniformDistribution.class;
            case 1:
                return DropOut.class;
            case 2:
                return DropOutInverted.class;
            case 3:
                return ProbablisticMerge.class;
            case 4:
                return Linspace.class;
            case 5:
                return Choice.class;
            case 6:
                return GaussianDistribution.class;
            case 7:
                return BernoulliDistribution.class;
            case 8:
                return BinomialDistribution.class;
            case 9:
                return BinomialDistributionEx.class;
            case 10:
                return LogNormalDistribution.class;
            case 11:
                return TruncatedNormalDistribution.class;
            case 12:
                return AlphaDropOut.class;
            case 13:
                return ExponentialDistribution.class;
            case 14:
                return ExponentialDistributionInv.class;
            case 15:
                return PoissonDistribution.class;
            case 16:
                return GammaDistribution.class;
            default:
                throw new UnsupportedOperationException("No known random op for op number: " + opNum);
        }
    }

    public static Class<?> pairwiseOpClass(int opNum){
        switch (opNum){
        case 0:
                throw new UnsupportedOperationException("OldFModOp (op number " + opNum + ") is no longer supported.");
        case 1:
                return CopyOp.class;
        case 2:
                throw new UnsupportedOperationException("OldDivOp (op number " + opNum + ") is no longer supported.");
        case 3:
                throw new UnsupportedOperationException("OldEqualTo (op number " + opNum + ") is no longer supported.");
        case 4:
                throw new UnsupportedOperationException("OldGreaterThan (op number " + opNum + ") is no longer supported.");
        case 5:
                throw new UnsupportedOperationException("OldLessThan (op number " + opNum + ") is no longer supported.");
        case 6:
                throw new UnsupportedOperationException("OldMulOp (op number " + opNum + ") is no longer supported.");
        case 7:
                return Pow.class;
        case 8:
                return RSubOp.class;
        case 9:
                return SubOp.class;
        case 10:
                return Eps.class;
        case 11:
                throw new UnsupportedOperationException("OldGreaterThanOrEqual (op number " + opNum + ") is no longer supported.");
        case 12:
                throw new UnsupportedOperationException("OldLessThanOrEqual (op number " + opNum + ") is no longer supported.");
        case 13:
                throw new UnsupportedOperationException("OldMax (op number " + opNum + ") is no longer supported.");
        case 14:
                throw new UnsupportedOperationException("OldMin (op number " + opNum + ") is no longer supported.");
        case 15:
                throw new UnsupportedOperationException("OldNotEqualTo (op number " + opNum + ") is no longer supported.");
        case 16:
                return Set.class;
        case 17:
                return Axpy.class;
        case 18:
                return RDivOp.class;
        case 45:
                return CompareAndSet.class;
        case 46:
                return CompareAndReplace.class;
        case 56:
                return And.class;
        case 57:
                return Or.class;
        case 58:
                return Xor.class;
        case 59:
                return RemainderOp.class;
        case 60:
                throw new UnsupportedOperationException("OldFModOp (op number " + opNum + ") is no longer supported.");
        case 69:
                throw new UnsupportedOperationException("OldATan2 (op number " + opNum + ") is no longer supported.");
        case 20:
                throw new UnsupportedOperationException("OldFloorDivOp (op number " + opNum + ") is no longer supported.");
        case 24:
                return RelativeError.class;
        case 25:
                return BinaryRelativeError.class;
        case 26:
                return BinaryMinimalRelativeError.class;
        case 92:
                return PowDerivative.class;
        default:
            throw new UnsupportedOperationException("No known pairwise op for op number: " + opNum);
        }
    }

    /**
     * PAIRWISE_BOOL_OPS (libnd4j/include/loops/legacy_ops.h:161-163) numbers opNum identically to
     * BROADCAST_BOOL_OPS/SCALAR_BOOL_OPS. Native {@code DISPATCH_BY_OPNUM_TT(exec, ...,
     * PAIRWISE_BOOL_OPS)} (libnd4j/include/loops/cpu/pairwise_bool.cpp) expands over all 12 entries
     * unconditionally, and the JNI-exported {@code execPairwiseTransformBool(extraPointers, opNum,
     * ...)} (libnd4j/include/legacy/NativeOps.h) is a raw {@code int opNum} passthrough -- the same
     * opNum-unrestricted reachability proof as {@link #broadcastBoolOpClass}. Only 3 (Eps), 7
     * (And), 8 (Or), 9 (Xor) had a resolved class; 0 (EqualTo), 1 (GreaterThan), 2 (LessThan), 4
     * (GreaterThanOrEqual), 5 (MatchCondition), 6 (NotEqualTo), 10 (Not), 11 (LessThanOrEqual) are
     * resolved here by new {@code Pairwise*} classes under {@code
     * org.nd4j.linalg.api.ops.impl.transforms.pairwise.bool}, prefixed to avoid two distinct
     * collision hazards: (a) {@code EqualTo}/{@code GreaterThan}/{@code LessThan}/{@code
     * GreaterThanOrEqual}/{@code NotEqualTo}/{@code LessThanOrEqual} are already resolved by {@link
     * #broadcastOpClass} via the star-imported {@code
     * org.nd4j.linalg.api.ops.impl.transforms.custom.*} classes of the same simple name -- an
     * explicit import of a same-named class from this package would shadow those star imports for
     * every unqualified use in this file (JLS single-type-import-over-star precedence); (b) {@code
     * Not} and {@code MatchCondition} are already taken by other, unrelated classes (this exact
     * package's own TRANSFORM_BOOL-shaped {@code Not}, and {@code
     * org.nd4j.linalg.api.ops.impl.reduce.longer.MatchCondition}, respectively).
     */
    public static Class<?> pairwiseBoolOpClass(int opNum){
        switch (opNum){
            case 0:
                return PairwiseEqualTo.class;
            case 1:
                return PairwiseGreaterThan.class;
            case 2:
                return PairwiseLessThan.class;
            case 3:
                return Eps.class;
            case 4:
                return PairwiseGreaterThanOrEqual.class;
            case 5:
                return PairwiseMatchCondition.class;
            case 6:
                return PairwiseNotEqualTo.class;
            case 7:
                return And.class;
            case 8:
                return Or.class;
            case 9:
                return Xor.class;
            case 10:
                return PairwiseNot.class;
            case 11:
                return PairwiseLessThanOrEqual.class;
            default:
                throw new UnsupportedOperationException("No known pairwise bool op for op number: " + opNum);
        }
    }

    /**
     * INDEX_REDUCE_OPS (libnd4j/include/loops/legacy_ops.h:195-196): native {@code
     * DISPATCH_BY_OPNUM_TT(..., INDEX_REDUCE_OPS)} (libnd4j/include/loops/cpu/indexreduce.hpp)
     * expands unconditionally and the JNI-exported {@code execIndexReduce}/{@code
     * execIndexReduceScalar} are opNum-unrestricted. Opnums 0 (IndexMax), 1 (IndexMin), 2
     * (IndexAbsoluteMax), 3 (IndexAbsoluteMin) had no Java class -- unlike {@link FirstIndex}/
     * {@link LastIndex} (condition search), these are plain index-of-extremum accumulations with
     * no {@code Condition} parameter; the custom {@code argmax}/{@code argamax}/{@code argamin}
     * declarable ops (libnd4j/include/ops/declarable/generic/reduce/arg*.cpp) are independent
     * implementations that do not call these functors, so there is no existing declarable to alias
     * to either. Resolved by {@link IndexMax}, {@link IndexMin}, {@link IndexAbsoluteMax}, {@link
     * IndexAbsoluteMin} (package {@code org.nd4j.linalg.api.ops.impl.indexaccum}).
     */
    public static Class<?> indexReduceClass(int opNum){
        switch (opNum){
            case 0:
                return IndexMax.class;
            case 1:
                return IndexMin.class;
            case 2:
                return IndexAbsoluteMax.class;
            case 3:
                return IndexAbsoluteMin.class;
            case 4:
                return FirstIndex.class;
            case 5:
                return LastIndex.class;
            default:
                throw new UnsupportedOperationException("No known index reduce op for op number: " + opNum);
        }
    }

    public static Class<?> varianceOpClass(int opNum){
        switch (opNum){
            case 0:
                return Variance.class;
            case 1:
                return StandardDeviation.class;
            default:
                throw new UnsupportedOperationException("No known variance op for op number: " + opNum);
        }
    }

    /**
     * TRANSFORM_BOOL_OPS (libnd4j/include/loops/legacy_ops.h:66-68): native {@code
     * DISPATCH_BY_OPNUM_TT(exec, ..., TRANSFORM_BOOL_OPS)} (libnd4j/include/loops/cpu/transform/
     * transform_bool.cpp) expands unconditionally and the JNI-exported {@code execTransformBool}
     * is opNum-unrestricted. Opnums 4 (IsInfOrNan), 6 (IsPositive), 8 (IsNegative) had no Java
     * class; their native functors ({@code DECLARE_REDUCE_SIMD_SAFE_OP(IsInfOrNan/IsPositive/
     * IsNegative, ...)} in libnd4j/include/ops/ops.h) are the same functor pool REDUCE_BOOL_OPS
     * reuses under different opNums (see {@link #reduceBoolOpClass}), confirming they are real,
     * already-compiled kernels, not stubs. Resolved by {@link IsInfOrNan}, {@link IsPositive},
     * {@link IsNegative} (package {@code org.nd4j.linalg.api.ops.impl.transforms.bool}).
     */
    public static Class<?> transformBoolOpClass(int opNum){
        switch (opNum){
            case 1:
                return org.nd4j.linalg.api.ops.impl.transforms.bool.IsInf.class;
            case 2:
                return org.nd4j.linalg.api.ops.impl.transforms.bool.IsNaN.class;
            case 3:
                return org.nd4j.linalg.api.ops.impl.transforms.bool.IsFinite.class;
            case 4:
                return IsInfOrNan.class;
            case 5:
                return org.nd4j.linalg.api.ops.impl.transforms.bool.MatchConditionTransform.class;
            case 6:
                return IsPositive.class;
            case 7:
                return org.nd4j.linalg.api.ops.impl.transforms.bool.BooleanNot.class;
            case 8:
                return IsNegative.class;
            default:
                throw new UnsupportedOperationException("No known transform bool op for op number: " + opNum);
        }
    }

    public static Class<?> transformAnyOpClass(int opNum){
        switch (opNum){
            case 0:
                return Assign.class;
            case 1:
                return Set.class;
            case 4:
                return PowPairwise.class;
            case 14:
                return RemainderOp.class;
            default:
                throw new UnsupportedOperationException("No known transform any op for op number: " + opNum);
        }
    }

    public static Class<?> transformFloatingOpClass(int opNum){
        switch (opNum){
            case 1:
                return Sqrt.class;
            case 3:
                return RSqrt.class;
            default:
                throw new UnsupportedOperationException("No known transform floating op for op number: " + opNum);
        }
    }

}
