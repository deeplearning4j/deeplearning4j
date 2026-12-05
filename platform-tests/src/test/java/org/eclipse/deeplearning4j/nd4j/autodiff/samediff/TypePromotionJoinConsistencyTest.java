/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * ADR-0166 phase-A gate: native {@code DataTypeUtils::resultType}/{@code accumulatorType} and
 * Java's {@code DataType.resultType}/{@code DataType.accumulator} must be the same function. The
 * native KernelSpec catalog report ({@code KernelSpecConsistency.cpp}'s
 * {@code formatKernelSpecCatalogReport}) emits one "promote"/"promoteUnary" line per ordered pair
 * / per type over the 15 arithmetic DataTypes (BOOL, 8 integer types, 6 float types); this test
 * re-derives the same answer from Java and independently re-checks "never narrower than either
 * operand" from DataType's own primitive properties (isFPType/isIntType/width/exponentBits/
 * mantissaBits), not by re-running the join's own algorithm.
 */
@Tag(TagNames.FULL_CI)
@Tag("dsp")
public class TypePromotionJoinConsistencyTest {

    private static final Pattern PROMOTE = Pattern.compile(
            "^promote policy=RESULT_TYPE a=(-?\\d+) b=(-?\\d+) result=(-?\\d+)$", Pattern.MULTILINE);
    private static final Pattern PROMOTE_UNARY = Pattern.compile(
            "^promoteUnary policy=ACCUMULATOR a=(-?\\d+) result=(-?\\d+)$", Pattern.MULTILINE);

    // The 15 arithmetic DataTypes resultType()/accumulator() are defined over: BOOL, 8 integer
    // types, 6 float types -- ElementTypeTable.h's kElementKindCount domain minus NONE. Every
    // other DataType (UTF*, COMPRESSED, HALF2, QINT*, ANY, AUTO, INHERIT, UNKNOWN) is outside the
    // join and not emitted by the native report.
    private static final Set<Integer> ARITHMETIC_ORDINALS = Set.of(
            1, 2, 19, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 17);

    @Test
    public void resultTypeAgreesWithJavaAndNeverNarrows() {
        NativeOps nativeOps = Nd4j.getNativeOps();
        String report = nativeOps.kernelSpecCatalogInventoryReport();
        Matcher m = PROMOTE.matcher(report);
        int pairsChecked = 0;
        while (m.find()) {
            int aOrdinal = Integer.parseInt(m.group(1));
            int bOrdinal = Integer.parseInt(m.group(2));
            int nativeResultOrdinal = Integer.parseInt(m.group(3));
            if (!ARITHMETIC_ORDINALS.contains(aOrdinal) || !ARITHMETIC_ORDINALS.contains(bOrdinal))
                continue;
            pairsChecked++;

            DataType a = DataType.fromInt(aOrdinal);
            DataType b = DataType.fromInt(bOrdinal);
            DataType nativeResult = DataType.fromInt(nativeResultOrdinal);
            DataType javaResult = a.resultType(b);

            assertEquals(nativeResult, javaResult,
                    () -> "native and Java resultType disagree for " + a + " x " + b
                            + ": native=" + nativeResult + " java=" + javaResult);
            assertTrue(coversOperand(javaResult, a),
                    () -> javaResult + " (result of " + a + " x " + b + ") is narrower than " + a);
            assertTrue(coversOperand(javaResult, b),
                    () -> javaResult + " (result of " + a + " x " + b + ") is narrower than " + b);

            DataType reversed = b.resultType(a);
            assertEquals(javaResult, reversed,
                    () -> "resultType is not symmetric: " + a + " x " + b + " = " + javaResult
                            + " but " + b + " x " + a + " = " + reversed);
        }
        assertTrue(pairsChecked > 0, "no RESULT_TYPE lines found in the KernelSpec catalog report:\n" + report);
        assertEquals(ARITHMETIC_ORDINALS.size() * ARITHMETIC_ORDINALS.size(), pairsChecked,
                "expected every ordered pair of the 15 arithmetic DataTypes to be reported");
    }

    @Test
    public void accumulatorAgreesWithJavaAndNeverNarrows() {
        NativeOps nativeOps = Nd4j.getNativeOps();
        String report = nativeOps.kernelSpecCatalogInventoryReport();
        Matcher m = PROMOTE_UNARY.matcher(report);
        int checked = 0;
        while (m.find()) {
            int aOrdinal = Integer.parseInt(m.group(1));
            int nativeResultOrdinal = Integer.parseInt(m.group(2));
            if (!ARITHMETIC_ORDINALS.contains(aOrdinal))
                continue;
            checked++;

            DataType a = DataType.fromInt(aOrdinal);
            DataType nativeResult = DataType.fromInt(nativeResultOrdinal);
            DataType javaResult = a.accumulator();

            assertEquals(nativeResult, javaResult,
                    () -> "native and Java accumulator disagree for " + a
                            + ": native=" + nativeResult + " java=" + javaResult);
            assertTrue(coversOperand(javaResult, a),
                    () -> javaResult + " (accumulator of " + a + ") is narrower than " + a);
        }
        assertEquals(ARITHMETIC_ORDINALS.size(), checked,
                "expected every one of the 15 arithmetic DataTypes to be reported");
    }

    // "Never narrower than the operand", re-derived from DataType's own primitive properties
    // rather than the join's internal algorithm, so this is an independent check rather than a
    // restatement of resultType()/accumulator()'s own logic.
    private static boolean coversOperand(DataType result, DataType operand) {
        if (result == operand || operand == DataType.BOOL) return true;
        if (operand.isFPType()) {
            return result.isFPType()
                    && result.exponentBits() >= operand.exponentBits()
                    && result.mantissaBits() >= operand.mantissaBits();
        }
        // Integer operand: the result is a float (its kind won outright), or DOUBLE (the
        // UINT64-vs-signed escape hatch), or an integer at least as wide in bytes.
        return result.isFPType() || result == DataType.DOUBLE || result.width() >= operand.width();
    }
}
