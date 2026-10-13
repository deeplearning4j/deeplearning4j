/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import java.util.Collections;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.DynamicCustomOp;

import static org.junit.jupiter.api.Assertions.*;

/** Explicit op names must be available before superclass symbolic registration. */
class NamedCustomOpRegistrationTest {
    @Test
    void namedCustomOpsRegisterDistinctNamesAndArguments() {
        try (SameDiff sd = SameDiff.create()) {
            SDVariable seed = sd.placeHolder("seed", DataType.LONG);
            DynamicCustomOp first = namedSeedOp(sd, seed);
            DynamicCustomOp second = namedSeedOp(sd, seed);
            assertEquals("set_seed", first.opName());
            assertEquals("set_seed", second.opName());
            assertNotNull(first.getOwnName());
            assertNotNull(second.getOwnName());
            assertNotEquals(first.getOwnName(), second.getOwnName());
            assertSame(first, sd.getOps().get(first.getOwnName()).getOp());
            assertSame(second, sd.getOps().get(second.getOwnName()).getOp());
            assertArrayEquals(new SDVariable[]{seed}, first.args());
            assertArrayEquals(new SDVariable[]{seed}, second.args());
            DynamicCustomOp withFlag = new DynamicCustomOp("set_seed", sd, new SDVariable[]{seed}, false) {
                @Override
                public List<DataType> calculateOutputDataTypes(List<DataType> inputs) {
                    return Collections.singletonList(DataType.FLOAT);
                }
            };
            assertEquals("set_seed", withFlag.opName());
            assertNotEquals(first.getOwnName(), withFlag.getOwnName());
            assertNotEquals(second.getOwnName(), withFlag.getOwnName());
            assertSame(withFlag, sd.getOps().get(withFlag.getOwnName()).getOp());
            assertArrayEquals(new SDVariable[]{seed}, withFlag.args());
        }
    }

    private static DynamicCustomOp namedSeedOp(SameDiff sd, SDVariable seed) {
        return new DynamicCustomOp("set_seed", sd, new SDVariable[]{seed}) {
            @Override
            public List<DataType> calculateOutputDataTypes(List<DataType> inputs) {
                return Collections.singletonList(DataType.FLOAT);
            }
        };
    }
}
