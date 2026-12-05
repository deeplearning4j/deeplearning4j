/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import java.util.HashSet;
import java.util.Set;
import java.util.stream.Stream;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Real eager helper qualification: an ARM absence is a skip, not evidence. */
@Tag("dsp")
class AclEagerParityTest {
    static Stream<String> layouts() {
        return Stream.of("dense", "offset", "outputView", "inPlace");
    }

    private static Set<String> artifacts(String report) {
        Set<String> result = new HashSet<>();
        for (String line : report.split("\n")) {
            if (!line.startsWith("COVERAGE_OBSERVED acl ")) continue;
            String[] columns = line.split(" ");
            if (columns.length >= 13 && columns[12].startsWith("acl-eager/")) result.add(columns[12]);
        }
        return result;
    }

    @ParameterizedTest(name = "eager/{0}")
    @MethodSource("layouts")
    void realHelperMatchesIndependentNativeReferenceAndKeepsOutputView(String layout) {
        LaneUnderTest.ARM_ACL.requireRunnable();
        boolean helpers = Nd4j.getEnvironment().helpersAllowed();
        boolean dense = "dense".equals(layout);
        long[] parentShape = dense ? new long[]{3, 4} : new long[]{6, 8};
        try (INDArray inputParent = Nd4j.create(DataType.FLOAT, parentShape);
             INDArray outputParent = Nd4j.create(DataType.FLOAT, parentShape)) {
            inputParent.assign(-99.0);
            outputParent.assign(-77.0);
            INDArray input = dense ? inputParent : "offset".equals(layout)
                    ? inputParent.get(NDArrayIndex.interval(1, 4), NDArrayIndex.interval(2, 6))
                    : inputParent.get(NDArrayIndex.interval(0, 3), NDArrayIndex.interval(0, 4));
            INDArray output = dense ? outputParent : "inPlace".equals(layout) ? input : outputParent.get(
                    NDArrayIndex.interval("outputView".equals(layout) ? 1 : 0, "outputView".equals(layout) ? 4 : 3),
                    NDArrayIndex.interval("outputView".equals(layout) ? 2 : 0, "outputView".equals(layout) ? 6 : 4));
            try {
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 4; ++c) input.putScalar(r, c, r * 4 + c - 5);
                try (INDArray referenceInput = input.dup('c');
                     INDArray expected = Nd4j.create(DataType.FLOAT, 3, 4)) {
                    Nd4j.getEnvironment().allowHelpers(false);
                    Nd4j.exec(DynamicCustomOp.builder("hardsigmoid").addInputs(referenceInput).addOutputs(expected).build());
                    Set<String> before = artifacts(Nd4j.getNativeOps().kernelSpecObservedCoverageReport());
                    Nd4j.getEnvironment().allowHelpers(true);
                    Nd4j.exec(DynamicCustomOp.builder("hardsigmoid").addInputs(input).addOutputs(output)
                            .callInplace("inPlace".equals(layout)).build());
                    for (int r = 0; r < 3; ++r)
                        for (int c = 0; c < 4; ++c)
                            assertEquals(expected.getDouble(r, c), output.getDouble(r, c));
                    if (!dense && !"inPlace".equals(layout)) assertEquals(-77.0, outputParent.getDouble(5, 7));
                    String report = Nd4j.getNativeOps().kernelSpecObservedCoverageReport();
                    boolean witnessed = false;
                    for (String line : report.split("\n")) {
                        if (!line.startsWith("COVERAGE_OBSERVED acl ")) continue;
                        String[] columns = line.split(" ");
                        if (columns.length < 13 || !columns[12].startsWith("acl-eager/") || before.contains(columns[12])) continue;
                        assertEquals("F32", columns[3]);
                        assertEquals("F32", columns[10]);
                        assertEquals("F32", columns[11]);
                        assertEquals("1", columns[6], "eager API reachability is not compilation");
                        assertEquals("1", columns[7], "configuration is not successful execution");
                        assertEquals("0", columns[8], "a fresh eager invocation has no cache reuse");
                        assertTrue(columns[2].startsWith("declarable/"));
                        assertFalse(columns[4].isEmpty());
                        witnessed = true;
                    }
                    assertTrue(witnessed, "real ACL eager compiled/executed evidence required, never a native supplier: " + report);
                }
            } finally {
                if (output != input && output != outputParent) output.close();
                if (input != inputParent) input.close();
            }
        } finally {
            Nd4j.getEnvironment().allowHelpers(helpers);
        }
    }
}
