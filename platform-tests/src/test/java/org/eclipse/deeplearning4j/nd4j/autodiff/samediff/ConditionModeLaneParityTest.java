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

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.conditions.Condition;
import org.nd4j.linalg.indexing.conditions.Conditions;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Every Conditions.ConditionMode through the CPU-MLIR lane's MatchConditionBool row (KernelSpecOpTable.cpp
 * matchConditionEquation: conditionModeTable + conditionModeTail, the table CompareAndSet, CompareAndReplace and
 * MatchCondition share) against the eager native functor (ops.h simdOps::conditionHolds), bit-exact, at every
 * integer storage type's extremes.
 *
 * <p>The lane-row sweep (KernelSpecLaneRowParityTest) only ever runs a row's declared default scalars, so it reaches
 * one mode with compare 0 and never these. Native decides the tolerance and magnitude modes exactly (ADR-0174:
 * |a - b| in the unsigned type of the same width, |MIN| as the largest magnitude); the probe values hold the type's
 * minimum and maximum and a comparand of -1 or 5, so a lane that takes |.| or a difference in the storage type's
 * own width wraps where native does not.
 */
@DisplayName("Condition modes on the CPU-MLIR lane at integer extremes (ADR-0174)")
class ConditionModeLaneParityTest {

    private static final String MLIR_CPU = "MLIR CPU JIT";

    private static final DataType[] TYPES = {DataType.BYTE, DataType.SHORT, DataType.INT, DataType.LONG,
            DataType.UBYTE, DataType.UINT16, DataType.UINT32, DataType.UINT64};

    static final class Case {
        final DataType type;
        final String name;
        final Condition condition;

        Case(DataType type, String name, Condition condition) {
            this.type = type;
            this.name = name;
            this.condition = condition;
        }

        @Override
        public String toString() {
            return type + "/" + name;
        }
    }

    static Stream<Case> cases() {
        List<Case> cases = new ArrayList<>();
        for (DataType type : TYPES) {
            double[] comparands = type.isSigned() ? new double[]{5, -1} : new double[]{5, 0};
            for (double c : comparands) {
                cases.add(new Case(type, "epsEquals(" + c + ")", Conditions.equals(c)));
                cases.add(new Case(type, "epsNotEquals(" + c + ")", Conditions.epsNotEquals(c)));
                cases.add(new Case(type, "lessThan(" + c + ")", Conditions.lessThan(c)));
                cases.add(new Case(type, "greaterThan(" + c + ")", Conditions.greaterThan(c)));
                cases.add(new Case(type, "lessThanOrEqual(" + c + ")", Conditions.lessThanOrEqual(c)));
                cases.add(new Case(type, "greaterThanOrEqual(" + c + ")", Conditions.greaterThanOrEqual(c)));
                cases.add(new Case(type, "absLessThan(" + c + ")", Conditions.absLessThan(c)));
                cases.add(new Case(type, "absGreaterThan(" + c + ")", Conditions.absGreaterThan(c)));
                cases.add(new Case(type, "exactEquals(" + c + ")", Conditions.exactEquals(c)));
                cases.add(new Case(type, "notEquals(" + c + ")", Conditions.notEquals(c)));
                cases.add(new Case(type, "absGreaterThanOrEqual(" + c + ")", Conditions.absGreaterThanOrEqual(c)));
                cases.add(new Case(type, "absLessThanOrEqual(" + c + ")", Conditions.absLessThanOrEqual(c)));
                cases.add(new Case(type, "absEquals(" + c + ")", Conditions.absEquals(c)));
            }
            cases.add(new Case(type, "isInfinite", Conditions.isInfinite()));
            cases.add(new Case(type, "isNan", Conditions.isNan()));
            cases.add(new Case(type, "isFinite", Conditions.isFinite()));
            cases.add(new Case(type, "notFinite", Conditions.notFinite()));
        }
        return cases.stream();
    }

    private static long signedMax(DataType type) {
        int bits = 8 * type.width();
        return bits == 64 ? Long.MAX_VALUE : (1L << (bits - 1)) - 1;
    }

    private static long signedMin(DataType type) {
        int bits = 8 * type.width();
        return bits == 64 ? Long.MIN_VALUE : -(1L << (bits - 1));
    }

    /** The probe values, created in {@code type}: both extremes, their neighbours, and the comparands' neighbourhood. */
    private static INDArray values(DataType type) {
        if (type.isSigned()) {
            long min = signedMin(type);
            long max = signedMax(type);
            return Nd4j.createFromArray(min, min + 1, -6L, -5L, -4L, -2L, -1L, 0L, 1L, 4L, 5L, 6L, max - 1, max)
                    .castTo(type);
        }
        // UINT64's maximum is not a long; its largest probe is Long.MAX_VALUE.
        long max = type == DataType.UINT64 ? Long.MAX_VALUE : (1L << (8 * type.width())) - 1;
        return Nd4j.createFromArray(0L, 1L, 4L, 5L, 6L, 100L, max - 1, max).castTo(type);
    }

    private static SDVariable apply(SameDiff sd, Case c) {
        SDVariable x = sd.placeHolder("x", c.type, values(c.type).shape());
        return sd.matchCondition("out", x, c.condition);
    }

    /** Eager, no-DSP, helpers-off native reference: the plain op-by-op functor. */
    private static INDArray nativeReference(Case c, INDArray input) {
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Environment env = Nd4j.getEnvironment();
        boolean helpersWereAllowed = env.helpersAllowed();
        env.allowHelpers(false);
        try (SameDiff reference = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            apply(reference, c);
            reference.setOutputs("out");
            Map<String, INDArray> placeholders = new HashMap<>();
            placeholders.put("x", input);
            return reference.output(placeholders, "out").get("out").dup();
        } finally {
            env.allowHelpers(helpersWereAllowed);
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("cases")
    void laneMatchesNative(Case c) {
        assumeTrue(!Nd4j.backends().isCudaAvailable(), "CPU-MLIR lane targets the native CPU backend");
        INDArray input = values(c.type);
        INDArray expected = nativeReference(c, input);
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            apply(sd, c);
            sd.setOutputs("out");
            Map<String, INDArray> placeholders = new HashMap<>();
            placeholders.put("x", input);

            // Warm-up compiles the plan so its segments can be routed to the CPU-MLIR lane.
            sd.output(placeholders, "out");
            DspHandle handle = sd.dsp();
            DspPlanCompilation.requireCompiled(handle, c + " warm-up before MLIR override");
            DspPlanCompilation.requireSegmentBackend(handle, MLIR_CPU);
            for (int i = 0; i < handle.numSegments(); i++) {
                try {
                    BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), i, MLIR_CPU);
                } catch (IllegalStateException declined) {
                    // The lane's own admission refused the slot (e.g. a value-class condition carries compare -1,
                    // which unsigned storage cannot hold): an honest decline, never a wrong result. Every cell the
                    // lane admits is still held to bit-exactness below.
                    String reason = String.valueOf(declined.getMessage());
                    assumeTrue(!reason.contains("does not admit"), c + ": lane declines: " + reason);
                    throw declined;
                }
                handle.invalidateSegmentCache(i);
            }
            INDArray actual = DspPlanCompilation.executeUntilLaneExecuted(handle,
                    () -> sd.output(placeholders, "out").get("out"), c.toString());

            assertEquals(expected.dataType(), actual.dataType(), c + ": dtype");
            boolean[] expectedBits = toBooleans(expected);
            boolean[] actualBits = toBooleans(actual.dup());
            assertArrayEquals(expectedBits, actualBits, c + ": lane differs from native over x="
                    + Arrays.toString(input.data().asLong()) + " native=" + Arrays.toString(expectedBits)
                    + " lane=" + Arrays.toString(actualBits));
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    private static boolean[] toBooleans(INDArray array) {
        long[] raw = array.castTo(DataType.LONG).data().asLong();
        boolean[] out = new boolean[raw.length];
        for (int i = 0; i < raw.length; i++) out[i] = raw[i] != 0;
        return out;
    }
}
