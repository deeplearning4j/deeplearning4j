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

package org.nd4j.linalg.api.ops.executioner;

import org.nd4j.linalg.api.buffer.DataType;
/**
 * How a scalar op stores a scalar given as a Java {@link Number}.
 *
 * <p>Only the storage of the value is decided here. The type x, the scalar operand and z are computed in is native's
 * alone (ADR-0203 §8): the executioners pass the operands as they are to the {@code LegacyScalarOp} /
 * {@code LegacyScalarBoolOp} wrappers (ADR-0203 §7), which convert them by libnd4j's {@code ScalarOperandTypes.h}
 * to a compute type that narrows none of them.</p>
 */
public final class ScalarKernelOperands {

    private ScalarKernelOperands() {
    }

    /**
     * The storage type of a scalar op's scalar operand built from a value: the type the op
     * computes in when x is floating or x's type holds the value exactly, otherwise DOUBLE.
     *
     * <p>This is libnd4j's one value rule ({@code LegacyScalarOp}/{@code LegacyScalarBoolOp}'s
     * tArg path, {@code bindKernelExprTArgInputs}), which DSP plans, flat graphs and every compiled
     * lane apply: they carry the scalar as a double tArg, so the rule can depend only on the value,
     * never on the boxed {@code Number} type. A whole value x's type holds stays in x's type
     * ({@code intArr.add(2.0)} computes in INT); a value it does not hold, fractional or out of
     * range ({@code byteArr.add(300)}, {@code boolArr.add(2)}), widens to DOUBLE rather than being
     * narrowed into x's type.
     *
     * @param x     the op's input type
     * @param z     the op's output type, or null when the executioner allocates it from x
     * @param value the scalar value
     */
    public static DataType scalarStorageType(DataType x, DataType z, Number value) {
        if (x.isFPType() || holdsExactly(x, value.doubleValue())) {
            return z == null ? x : commonType(x, z);
        }
        return DataType.DOUBLE;
    }

    /** The narrowest type holding every value of both types. */
    private static DataType commonType(DataType a, DataType b) {
        if (a == b) {
            return a;
        }
        int widthA = a.width();
        int widthB = b.width();
        if (a.isFPType() != b.isFPType()) {
            // The smallest floating type holding every value of the non-floating operand.
            int other = a.isFPType() ? widthB : widthA;
            DataType holding = other == 1 ? DataType.HALF : other == 2 ? DataType.FLOAT : DataType.DOUBLE;
            return commonType(a.isFPType() ? a : b, holding);
        }
        if (a.isFPType()) {
            if (widthA != widthB) {
                return widthA > widthB ? a : b;
            }
            // Equally wide encodings (HALF and BFLOAT16, the two FLOAT8s) meet in the next wider type.
            return widthA == 1 ? DataType.HALF : DataType.FLOAT;
        }
        if (a == DataType.BOOL) {
            return b;
        }
        if (b == DataType.BOOL) {
            return a;
        }
        boolean unsignedA = !a.isSigned();
        boolean unsignedB = !b.isSigned();
        if (unsignedA == unsignedB) {
            return widthA >= widthB ? a : b;
        }
        int signedWidth = unsignedA ? widthB : widthA;
        int unsignedWidth = unsignedA ? widthA : widthB;
        if (signedWidth > unsignedWidth) {
            return unsignedA ? b : a;
        }
        switch (unsignedWidth) {
            case 1:
                return DataType.SHORT;
            case 2:
                return DataType.INT;
            case 4:
                return DataType.LONG;
            default:
                return DataType.DOUBLE;
        }
    }

    /** Whether a non-floating type holds a value exactly. */
    private static boolean holdsExactly(DataType type, double value) {
        if (Double.isNaN(value) || Double.isInfinite(value) || value != Math.rint(value)) {
            return false;
        }
        if (type == DataType.BOOL) {
            return value == 0.0 || value == 1.0;
        }
        int bits = 8 * type.width();
        if (!type.isSigned()) {
            return value >= 0.0 && value < Math.scalb(1.0, bits);
        }
        double bound = Math.scalb(1.0, bits - 1);
        return value >= -bound && value < bound;
    }
}
