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

package org.nd4j.autodiff.samediff.execution;

import org.nd4j.autodiff.functions.DifferentialFunction;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.internal.SameDiffOp;
import org.nd4j.linalg.api.ops.BaseBroadcastBoolOp;
import org.nd4j.linalg.api.ops.BaseBroadcastOp;
import org.nd4j.linalg.api.ops.BaseIndexAccumulation;
import org.nd4j.linalg.api.ops.BaseReduceBoolOp;
import org.nd4j.linalg.api.ops.BaseReduceFloatOp;
import org.nd4j.linalg.api.ops.BaseReduceLongOp;
import org.nd4j.linalg.api.ops.BaseReduceSameOp;
import org.nd4j.linalg.api.ops.BaseScalarBoolOp;
import org.nd4j.linalg.api.ops.BaseScalarOp;
import org.nd4j.linalg.api.ops.BaseTransformAnyOp;
import org.nd4j.linalg.api.ops.BaseTransformBoolOp;
import org.nd4j.linalg.api.ops.BaseTransformFloatOp;
import org.nd4j.linalg.api.ops.BaseTransformSameOp;
import org.nd4j.linalg.api.ops.BaseTransformStrictOp;
import org.nd4j.linalg.api.ops.CustomOp;
import org.nd4j.linalg.api.ops.Op;
import org.nd4j.linalg.api.ops.impl.reduce3.BaseReduce3Op;
import org.nd4j.linalg.api.ops.impl.summarystats.Variance;
import org.nd4j.linalg.api.ops.random.BaseRandomOp;

/**
 * Classifies a legacy (non-{@link CustomOp}) {@link Op} instance into the same
 * {@code (legacyOpType, legacyOpNum)} wire-protocol tuple {@link DynamicShapePlanCompiler}
 * stamps onto a compiled DSP slot (see its op-classification block), and reproduces
 * {@code sd::graph::legacyOpIdentityHash} (libnd4j/include/graph/LegacyOpTypeCodes.h) so a
 * caller can key a native lookup exactly the way a plan-owned legacy wrapper's descriptor is
 * keyed.
 *
 * <p>This is the single source for the "which Java op class maps to which legacy family" test:
 * callers such as {@link DynamicShapePlanCompiler} classify an op by calling {@link #classify(Op)}
 * instead of keeping their own {@code instanceof} chains that could drift apart. Eager legacy
 * execution needs no Java-side classification: every backend, TPU included, receives legacy ops
 * through the standard legacy exec* JNI entries.
 */
public final class LegacyOpIdentity {

    private LegacyOpIdentity() {
    }

    /** A legacy op's wire-protocol identity: {@link DynamicShapeSlot#LEGACY_NONE} means "not legacy". */
    public static final class Identity {
        public final int legacyOpType;
        public final int legacyOpNum;

        Identity(int legacyOpType, int legacyOpNum) {
            this.legacyOpType = legacyOpType;
            this.legacyOpNum = legacyOpNum;
        }

        public boolean isLegacy() {
            return legacyOpType != DynamicShapeSlot.LEGACY_NONE && legacyOpNum >= 0;
        }
    }

    /**
     * Classifies {@code op}. A {@link CustomOp} is never legacy (it already carries its own
     * canonical KernelSpec identity). For the families whose legacy numbering overlaps a plain
     * elementwise transform and a pairwise transform (TRANSFORM_SAME/TRANSFORM_ANY), the
     * disambiguation is {@link #executesPairwise}: two graph inputs for an op a SameDiff owns (the
     * {@code node.getInputVariables().size() >= 2} test {@link DynamicShapePlanCompiler} stamps a slot
     * with), else a bound y array ({@code NativeOpExecutioner}'s eager {@code op.y() != null}), so an
     * eager call, a compiled DSP slot and a routing key built before the first compile never classify
     * the same op differently.
     */
    public static Identity classify(Op op) {
        int legacyOpType = DynamicShapeSlot.LEGACY_NONE;
        int legacyOpNum = -1;

        if (op == null || op instanceof CustomOp) {
            return new Identity(legacyOpType, legacyOpNum);
        }

        if (op instanceof BaseTransformStrictOp) {
            legacyOpType = DynamicShapeSlot.LEGACY_TRANSFORM_STRICT;
            legacyOpNum = ((BaseTransformStrictOp) op).opNum();
        } else if (op instanceof BaseTransformSameOp) {
            legacyOpType = executesPairwise(op) ? DynamicShapeSlot.LEGACY_PAIRWISE_TRANSFORM
                    : DynamicShapeSlot.LEGACY_TRANSFORM_SAME;
            legacyOpNum = ((BaseTransformSameOp) op).opNum();
        } else if (op instanceof BaseTransformFloatOp) {
            legacyOpType = DynamicShapeSlot.LEGACY_TRANSFORM_FLOAT;
            legacyOpNum = ((BaseTransformFloatOp) op).opNum();
        } else if (op instanceof BaseTransformAnyOp) {
            legacyOpType = executesPairwise(op) ? DynamicShapeSlot.LEGACY_PAIRWISE_TRANSFORM
                    : DynamicShapeSlot.LEGACY_TRANSFORM_ANY;
            legacyOpNum = ((BaseTransformAnyOp) op).opNum();
        } else if (op instanceof BaseTransformBoolOp && ((BaseTransformBoolOp) op).opType() == Op.Type.PAIRWISE_BOOL) {
            legacyOpType = DynamicShapeSlot.LEGACY_PAIRWISE_BOOL;
            legacyOpNum = ((BaseTransformBoolOp) op).opNum();
        } else if (op instanceof BaseTransformBoolOp) {
            legacyOpType = DynamicShapeSlot.LEGACY_TRANSFORM_BOOL;
            legacyOpNum = ((BaseTransformBoolOp) op).opNum();
        } else if (op instanceof BaseScalarBoolOp) {
            legacyOpType = DynamicShapeSlot.LEGACY_SCALAR_BOOL;
            legacyOpNum = ((BaseScalarBoolOp) op).opNum();
        } else if (op instanceof BaseScalarOp) {
            legacyOpType = DynamicShapeSlot.LEGACY_SCALAR;
            legacyOpNum = ((BaseScalarOp) op).opNum();
        } else if (op instanceof BaseReduce3Op) {
            // Must precede BaseReduceFloatOp -- BaseReduce3Op extends BaseReduceFloatOp.
            legacyOpType = DynamicShapeSlot.LEGACY_REDUCE_3;
            legacyOpNum = ((BaseReduce3Op) op).opNum();
        } else if (op instanceof BaseReduceFloatOp) {
            legacyOpType = DynamicShapeSlot.LEGACY_REDUCE_FLOAT;
            legacyOpNum = ((BaseReduceFloatOp) op).opNum();
        } else if (op instanceof BaseReduceSameOp) {
            legacyOpType = DynamicShapeSlot.LEGACY_REDUCE_SAME;
            legacyOpNum = ((BaseReduceSameOp) op).opNum();
        } else if (op instanceof BaseReduceBoolOp) {
            legacyOpType = DynamicShapeSlot.LEGACY_REDUCE_BOOL;
            legacyOpNum = ((BaseReduceBoolOp) op).opNum();
        } else if (op instanceof BaseReduceLongOp) {
            legacyOpType = DynamicShapeSlot.LEGACY_REDUCE_LONG;
            legacyOpNum = ((BaseReduceLongOp) op).opNum();
        } else if (op instanceof Variance) {
            // Variance (and subclass StandardDeviation) extend BaseReduceOp directly, bypassing
            // the typed BaseReduce{Float,Same,Bool,Long} branches.
            legacyOpType = DynamicShapeSlot.LEGACY_STATS;
            legacyOpNum = ((Variance) op).opNum();
        } else if (op instanceof BaseIndexAccumulation) {
            legacyOpType = DynamicShapeSlot.LEGACY_INDEX_REDUCE;
            legacyOpNum = ((BaseIndexAccumulation) op).opNum();
        } else if (op instanceof BaseBroadcastBoolOp) {
            // Must precede BaseBroadcastOp in case of any hierarchy overlap.
            legacyOpType = DynamicShapeSlot.LEGACY_BROADCAST_BOOL;
            legacyOpNum = ((BaseBroadcastBoolOp) op).opNum();
        } else if (op instanceof BaseBroadcastOp) {
            legacyOpType = DynamicShapeSlot.LEGACY_BROADCAST;
            legacyOpNum = ((BaseBroadcastOp) op).opNum();
        } else if (op instanceof BaseRandomOp) {
            legacyOpType = DynamicShapeSlot.LEGACY_RANDOM;
            legacyOpNum = ((BaseRandomOp) op).opNum();
        }

        return new Identity(legacyOpType, legacyOpNum);
    }

    /**
     * Whether a TRANSFORM_SAME/TRANSFORM_ANY op executes as a pairwise transform (RemainderOp, Set,
     * PowPairwise: two inputs, PAIRWISE_TRANSFORM's numbering). An op a SameDiff owns is decided by its
     * graph inputs, exactly as {@link DynamicShapePlanCompiler} decides the slot it compiles: that holds
     * before any array is bound (a routing key set ahead of the first compile) as well as after. y() is
     * only bound once the op has executed, so it decides only an eager op no SameDiff owns.
     */
    private static boolean executesPairwise(Op op) {
        if (op instanceof DifferentialFunction) {
            DifferentialFunction function = (DifferentialFunction) op;
            SameDiff sameDiff = function.getSameDiff();
            String name = function.getOwnName();
            if (sameDiff != null && name != null) {
                SameDiffOp node = sameDiff.getOps().get(name);
                if (node != null && node.getInputsToOp() != null) {
                    return node.getInputsToOp().size() >= 2;
                }
            }
        }
        return op.y() != null;
    }

    /**
     * Bit-exact mirror of {@code sd::graph::legacyOpIdentityHash} (libnd4j/include/graph/
     * LegacyOpTypeCodes.h): an FNV-1a-style 64-bit hash over {@code (code, opNum)}. Java's
     * {@code long} is 64-bit two's complement; XOR and multiply overflow produce the identical
     * bit pattern C++'s {@code unsigned long long} wraparound arithmetic does, so this returns the
     * exact same value for the exact same inputs on both sides of the JNI boundary.
     */
    public static long legacyOpIdentityHash(int code, int opNum) {
        long hash = 0xcbf29ce484222325L;
        hash = (hash ^ (code & 0xFFFFFFFFL)) * 0x100000001b3L;
        hash = (hash ^ (opNum & 0xFFFFFFFFL)) * 0x100000001b3L;
        return hash;
    }
}
