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
package org.eclipse.deeplearning4j.nd4j.linalg.ops;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.buffer.Fp8Encoding;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.ScalarOp;
import org.nd4j.linalg.api.ops.custom.BitCast;
import org.nd4j.linalg.api.ops.impl.scalar.ScalarAdd;
import org.nd4j.linalg.api.ops.impl.scalar.ScalarDivision;
import org.nd4j.linalg.api.ops.impl.scalar.ScalarMax;
import org.nd4j.linalg.api.ops.impl.scalar.ScalarMin;
import org.nd4j.linalg.api.ops.impl.scalar.ScalarMultiplication;
import org.nd4j.linalg.api.ops.impl.scalar.ScalarReverseDivision;
import org.nd4j.linalg.api.ops.impl.scalar.ScalarReverseSubtraction;
import org.nd4j.linalg.api.ops.impl.scalar.ScalarSubtraction;
import org.nd4j.linalg.api.ops.impl.scalar.comparison.ScalarEquals;
import org.nd4j.linalg.api.ops.impl.scalar.comparison.ScalarGreaterThan;
import org.nd4j.linalg.api.ops.impl.scalar.comparison.ScalarLessThanOrEqual;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

import static org.junit.jupiter.api.Assertions.fail;

/**
 * FP8 scalar ops. The native scalar kernels have no FP8 instantiation, so an FP8 operand type computes in its FLOAT32
 * kernel type ({@code scalar_operands::scalarKernelType}, native's only copy of the rule): x widens
 * exactly, the scalar is held in x's FP8 type (a value of x's category rounds into x's type) and widens exactly, and an
 * FP8 result is narrowed once at the store. The result is therefore {@code fp8(float(x) op float(fp8(s)))}, and a
 * comparison is {@code float(x) cmp float(fp8(s))}.
 *
 * <p>The oracle runs the same op natively on the widened FLOAT x with the FP8-rounded scalar and narrows with
 * {@link Fp8Encoding}; the arithmetic is cross-checked against Java float, so it is not circular. Both routes are
 * covered: EAGER (Nd4j.exec, which the executioner runs as LegacyScalarOp / LegacyScalarBoolOp through execLegacyOp,
 * ADR-0203 section 7) and SAMEDIFF (a placeholder graph, which executes the same wrappers as plan slots).
 *
 * <p>Expected state without scalarKernelType: RED, every case reporting "threw ..." (execScalar / execScalarBool
 * select over SD_COMMON_TYPES, which has no FP8). With it: GREEN on nd4j-native and nd4j-cuda-12.9.
 */
@NativeTag
public class Fp8ScalarOpLegalizationTest extends BaseNd4jTestWithBackends {

    private static final DataType[] FP8 = {DataType.FLOAT8, DataType.FLOAT8_E5M2};

    /** Values: inexact in either FP8 type, an exact one, a subnormal-range one and one near E4M3's top. */
    private static final double[] VALUES = {0.3, -1.125, 3e-3, 300.0};

    private enum Op {
        ADD, SUB, MUL, DIV, RSUB, RDIV, MAX, MIN, GT, LTE, EQ;

        boolean comparison() {
            return this == GT || this == LTE || this == EQ;
        }
    }

    private enum Route {
        EAGER, SAMEDIFF
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void fp8ScalarOpsComputeInFloatWithOneRoundingAtTheStore(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        for (DataType type : FP8) {
            INDArray x = allCodes(type);
            for (Op op : Op.values()) {
                for (double value : VALUES) {
                    for (Route route : Route.values()) checkCase(type, x, op, value, route, failures);
                }
            }
        }
        if (!failures.isEmpty()) {
            int shown = Math.min(failures.size(), 60);
            fail(failures.size() + " FP8 scalar mismatches (first " + shown + "):\n"
                    + String.join("\n", failures.subList(0, shown)));
        }
    }

    private static void checkCase(DataType type, INDArray x, Op op, double value, Route route, List<String> failures) {
        String context = type + " " + op + " " + value + " " + route;
        INDArray actual;
        try {
            actual = route == Route.EAGER ? eager(op, x, value) : sameDiff(op, x, value);
        } catch (RuntimeException e) {
            failures.add(context + ": threw " + firstLine(e));
            return;
        }

        float held = Fp8Encoding.decode(type, Fp8Encoding.encode(type, value));
        INDArray xf = x.castTo(DataType.FLOAT);
        INDArray expected = eager(op, xf, held);
        float[] xs = xf.toFloatVector();

        if (op.comparison()) {
            if (actual.dataType() != DataType.BOOL) {
                failures.add(context + ": output dtype " + actual.dataType());
                return;
            }
            int[] want = expected.castTo(DataType.INT32).toIntVector();
            int[] got = actual.castTo(DataType.INT32).toIntVector();
            for (int i = 0; i < want.length; i++) {
                if (want[i] != got[i]) {
                    failures.add(String.format("%s [code 0x%02x = %s]: expected %d got %d", context, i, xs[i],
                            want[i], got[i]));
                }
            }
            return;
        }

        if (actual.dataType() != type) {
            failures.add(context + ": output dtype " + actual.dataType());
            return;
        }
        float[] floats = expected.toFloatVector();
        crossCheckFloatOracle(context, op, xs, held, floats, failures);
        int[] got = codesOf(actual);
        for (int i = 0; i < floats.length; i++) {
            int want = Fp8Encoding.encode(type, (double) floats[i]) & 0xFF;
            if (want != got[i]) {
                failures.add(String.format("%s [code 0x%02x = %s]: fp8(float op) = %s -> code 0x%02x, got 0x%02x",
                        context, i, xs[i], floats[i], want, got[i]));
            }
        }
    }

    private static INDArray eager(Op op, INDArray x, double value) {
        INDArray z = Nd4j.create(op.comparison() ? DataType.BOOL : x.dataType(), x.shape());
        Nd4j.exec(eagerOp(op, x, z, value));
        return z;
    }

    private static ScalarOp eagerOp(Op op, INDArray x, INDArray z, double value) {
        switch (op) {
            case ADD: return new ScalarAdd(x, null, z, value);
            case SUB: return new ScalarSubtraction(x, null, z, value);
            case MUL: return new ScalarMultiplication(x, null, z, value);
            case DIV: return new ScalarDivision(x, null, z, value);
            case RSUB: return new ScalarReverseSubtraction(x, null, z, value);
            case RDIV: return new ScalarReverseDivision(x, null, z, value);
            case MAX: return new ScalarMax(x, null, z, value);
            case MIN: return new ScalarMin(x, null, z, value);
            case GT: return new ScalarGreaterThan(x, z, value);
            case LTE: return new ScalarLessThanOrEqual(x, z, value);
            case EQ: return new ScalarEquals(x, z, value);
            default: throw new IllegalArgumentException("unhandled " + op);
        }
    }

    private static INDArray sameDiff(Op op, INDArray x, double value) {
        SameDiff sd = SameDiff.create();
        SDVariable in = sd.placeHolder("x", x.dataType(), x.shape());
        SDVariable out;
        switch (op) {
            case ADD: out = new ScalarAdd(sd, in, value).outputVariable(); break;
            case SUB: out = new ScalarSubtraction(sd, in, value).outputVariable(); break;
            case MUL: out = new ScalarMultiplication(sd, in, value).outputVariable(); break;
            case DIV: out = new ScalarDivision(sd, in, value).outputVariable(); break;
            case RSUB: out = new ScalarReverseSubtraction(sd, in, value).outputVariable(); break;
            case RDIV: out = new ScalarReverseDivision(sd, in, value).outputVariable(); break;
            case MAX: out = new ScalarMax(sd, in, value).outputVariable(); break;
            case MIN: out = new ScalarMin(sd, in, value).outputVariable(); break;
            case GT: out = new ScalarGreaterThan(sd, in, value).outputVariable(); break;
            case LTE: out = new ScalarLessThanOrEqual(sd, in, value).outputVariable(); break;
            case EQ: out = new ScalarEquals(sd, in, value).outputVariable(); break;
            default: throw new IllegalArgumentException("unhandled " + op);
        }
        return sd.output(Collections.singletonMap("x", x), out.name()).get(out.name());
    }

    /** Native FLOAT32 against Java float arithmetic on the decoded codes: the oracle above is not circular. */
    private static void crossCheckFloatOracle(String context, Op op, float[] xs, float s, float[] nativeFloats,
                                              List<String> failures) {
        for (int i = 0; i < xs.length; i++) {
            float a = xs[i];
            float java;
            switch (op) {
                case ADD: java = a + s; break;
                case SUB: java = a - s; break;
                case MUL: java = a * s; break;
                case DIV: java = a / s; break;
                case RSUB: java = s - a; break;
                case RDIV: java = s / a; break;
                default: return;
            }
            if (Float.isNaN(java) && Float.isNaN(nativeFloats[i])) continue;
            if (Float.floatToRawIntBits(java) != Float.floatToRawIntBits(nativeFloats[i])) {
                failures.add(String.format("%s [%d]: FLOAT32 oracle %s disagrees with Java float %s for %s, %s",
                        context, i, nativeFloats[i], java, a, s));
            }
        }
    }

    /** The 256 codes of an FP8 type in code order, through a bit cast, never a conversion. */
    private static INDArray allCodes(DataType type) {
        byte[] bytes = new byte[256];
        for (int i = 0; i < 256; i++) bytes[i] = (byte) i;
        INDArray array = Nd4j.create(type, 256);
        Nd4j.exec(new BitCast(Nd4j.createFromArray(bytes), type, array));
        return array;
    }

    private static int[] codesOf(INDArray fp8) {
        INDArray bytes = Nd4j.create(DataType.INT8, fp8.length());
        Nd4j.exec(new BitCast(fp8, DataType.INT8, bytes));
        int[] codes = bytes.toIntVector();
        for (int i = 0; i < codes.length; i++) codes[i] &= 0xFF;
        return codes;
    }

    private static String firstLine(RuntimeException e) {
        String message = String.valueOf(e.getMessage());
        for (String line : message.split("\n")) {
            if (line.contains("Unexpected error") || line.contains("Exception")) return line.trim();
        }
        return message.split("\n")[0];
    }

    @Override
    public char ordering() {
        return 'c';
    }
}
