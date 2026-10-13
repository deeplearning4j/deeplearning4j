/*
 * ******************************************************************************
 * *
 * *
 * * This program and the accompanying materials are made available under the
 * * terms of the Apache License, Version 2.0 which is available at
 * * https://www.apache.org/licenses/LICENSE-2.0.
 * *
 * * See the NOTICE file distributed with this work for additional
 * * information regarding copyright ownership.
 * * Unless required by applicable law or agreed to in writing, software
 * * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * * License for the specific language governing permissions and limitations
 * * under the License.
 * *
 * * SPDX-License-Identifier: Apache-2.0
 * *****************************************************************************
 */

package org.eclipse.deeplearning4j.nd4j.autodiff.serialization;

import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.functions.DifferentialFunction;
import org.nd4j.autodiff.samediff.serde.LegacyOpMapper;
import org.nd4j.common.tests.BaseND4JTest;
import org.nd4j.linalg.api.ops.Op;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastAddOp;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastCopyOp;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastDivOp;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastMulOp;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastRDivOp;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastRSubOp;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastSubOp;
import org.nd4j.linalg.api.ops.impl.scalar.comparison.ScalarAnd;
import org.nd4j.linalg.api.ops.impl.transforms.comparison.CompareAndReplace;
import org.nd4j.linalg.api.ops.impl.transforms.comparison.CompareAndSet;
import org.nd4j.linalg.api.ops.impl.transforms.comparison.Eps;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.BinaryMinimalRelativeError;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.BinaryRelativeError;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.RelativeError;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.Axpy;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.CopyOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.FModOp;
import org.nd4j.linalg.api.ops.impl.transforms.same.AMax;
import org.nd4j.linalg.api.ops.impl.transforms.same.AMin;
import org.nd4j.linalg.api.ops.impl.transforms.same.Max;
import org.nd4j.linalg.api.ops.impl.transforms.same.Min;
import org.nd4j.linalg.api.ops.impl.transforms.same.OneMinus;
import org.nd4j.linalg.api.ops.impl.transforms.same.Sign;
import org.nd4j.linalg.api.ops.impl.transforms.strict.TanDerivative;
import org.nd4j.linalg.api.ops.impl.transforms.strict.TanhDerivative;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * FlatBuffers writes a legacy node as (node.opType(), node.opNum()) and reads it back through
 * {@link LegacyOpMapper}; every legacy class must map back to itself.
 */
public class LegacyOpMapperRoundTripTest extends BaseND4JTest {

    private static void assertRoundTrip(DifferentialFunction op, int numInputs) {
        assertEquals(op.getClass(), LegacyOpMapper.getLegacyOpClassForId(op.opType(), op.opNum(), numInputs),
                op.getClass().getSimpleName() + " (" + op.opType() + ", " + op.opNum() + ", inputs " + numInputs + ")");
    }

    @Test
    void pairwiseTransformSameOpsUseTheirPairwiseNumbers() {
        // These share numbers with unary TRANSFORM_SAME ops (Sign 1, OneMinus 7, CompareAndSet 13) or
        // had no entry at all (10, 24-26, 34, 35).
        for (DifferentialFunction op : new DifferentialFunction[]{new CopyOp(), new Max(), new Min(), new Axpy(), new CompareAndReplace(), new FModOp(),
                new RelativeError(), new BinaryRelativeError(), new BinaryMinimalRelativeError(), new AMax(),
                new AMin()}) {
            assertRoundTrip(op, 2);
        }
        assertEquals(CompareAndSet.class, LegacyOpMapper.getLegacyOpClassForId(Op.Type.TRANSFORM_SAME, 12, 2));
    }

    @Test
    void unaryTransformSameOpsKeepTheirNumbers() {
        assertRoundTrip(new Sign(), 1);
        assertRoundTrip(new OneMinus(), 1);
        assertRoundTrip(new CompareAndSet(), 1);
        // Unknown arity still resolves ids that exist only in the pairwise numbering.
        assertEquals(RelativeError.class, LegacyOpMapper.getLegacyOpClassForId(Op.Type.TRANSFORM_SAME, 24));
    }

    @Test
    void broadcastScalarBoolPairwiseBoolAndStrictOpsMapToThemselves() {
        for (DifferentialFunction op : new DifferentialFunction[]{new BroadcastAddOp(), new BroadcastSubOp(), new BroadcastMulOp(), new BroadcastDivOp(),
                new BroadcastRDivOp(), new BroadcastRSubOp(), new BroadcastCopyOp()}) {
            assertRoundTrip(op, 2);
        }
        assertRoundTrip(new ScalarAnd(), 1);
        assertRoundTrip(new Eps(), 2);
        assertRoundTrip(new TanDerivative(), 1);
        assertRoundTrip(new TanhDerivative(), 1);
    }
}
