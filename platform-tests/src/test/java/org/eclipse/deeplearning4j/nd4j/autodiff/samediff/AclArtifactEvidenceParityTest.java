/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import java.util.Collections;
import java.util.HashSet;
import java.util.Map;
import java.util.Set;
import java.util.stream.Stream;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Requires a real ARM ACL artifact; a desktop skip is not device qualification. */
@Tag("dsp")
class AclArtifactEvidenceParityTest {
    static Stream<Arguments> storageAndLayouts() {
        return Stream.of(DataType.FLOAT, DataType.INT32).flatMap(type ->
                Stream.of("c", "f", "offset", "stepped").map(layout -> Arguments.of(type, layout)));
    }

    private static INDArray view(INDArray parent, String layout) {
        if ("offset".equals(layout)) {
            return parent.get(NDArrayIndex.interval(1, 4), NDArrayIndex.interval(2, 6));
        }
        if ("stepped".equals(layout)) {
            return parent.get(NDArrayIndex.interval(0, 2, 6), NDArrayIndex.interval(0, 2, 8));
        }
        return parent;
    }

    private static Set<String> artifactIds(String report) {
        Set<String> ids = new HashSet<>();
        for (String line : report.split("\n")) {
            if (!line.startsWith("COVERAGE_OBSERVED acl ")) continue;
            String[] fields = line.split(" ");
            if (fields.length >= 13 && fields[12].startsWith("acl-function-group/")) ids.add(fields[12]);
        }
        return ids;
    }

    @ParameterizedTest(name = "{0}/{1}")
    @MethodSource("storageAndLayouts")
    void exactStorageLayoutAndArtifactPhases(DataType type, String layout) {
        LaneUnderTest lane = LaneUnderTest.ARM_ACL;
        lane.requireRunnable();
        boolean enabled = InferenceSession.isDynamicShapePlanEnabled();
        Set<String> before = artifactIds(Nd4j.getNativeOps().kernelSpecObservedCoverageReport());
        boolean sliced = "offset".equals(layout) || "stepped".equals(layout);
        long[] shape = sliced ? new long[]{6, 8} : new long[]{3, 4};
        try (INDArray parent = Nd4j.create(type, shape, "f".equals(layout) ? 'f' : 'c');
             SameDiff sd = SameDiff.create()) {
            INDArray input = view(parent, layout);
            try {
                for (long r = 0; r < 3; ++r)
                    for (long c = 0; c < 4; ++c) input.putScalar(r, c, r * 4 + c - 5);
                SDVariable x = sd.placeHolder("x", type, 3, 4);
                x.add(x).mul("out", x);
                InferenceSession.setDynamicShapePlanEnabled(true);
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                Map<String, INDArray> feeds = Collections.singletonMap("x", input);
                INDArray actual = lane.executeInLane(sd, () -> sd.output(feeds, "out").get("out"), layout);
                DspHandle handle = sd.dsp();
                for (int call = 0; call < 3; ++call) {
                    actual = sd.output(feeds, "out").get("out");
                    assertEquals(type, actual.dataType());
                    // Independent scalar oracle AND the artifact-native eager path.
                    try (INDArray nativeSum = input.add(input);
                         INDArray nativeExpected = nativeSum.mul(input)) {
                        for (long r = 0; r < 3; ++r) {
                            for (long c = 0; c < 4; ++c) {
                                double value = input.getDouble(r, c);
                                assertEquals(2 * value * value, actual.getDouble(r, c));
                                assertEquals(nativeExpected.getDouble(r, c), actual.getDouble(r, c));
                            }
                        }
                    }
                    for (int segment = 0; segment < handle.numSegments(); ++segment) {
                        assertTrue(handle.segmentCompiledBackend(segment).contains("ARM ACL"));
                        String audit = handle.segmentCompilationAudit(segment);
                        assertTrue(audit.contains("\"wasCompiled\":true"), audit);
                        assertFalse(audit.contains("\"isNativeHandled\":true"), audit);
                    }
                    input.putScalar(0, 0, call + 2);
                }
                String dtype = LaneUnderTest.coverageDtypeCode(type);
                Set<String> observed = new HashSet<>();
                String report = Nd4j.getNativeOps().kernelSpecObservedCoverageReport();
                for (String line : report.split("\n")) {
                    if (!line.startsWith("COVERAGE_OBSERVED acl ")) continue;
                    String[] fields = line.split(" ");
                    if (fields.length < 13 || before.contains(fields[12])
                            || !fields[12].startsWith("acl-function-group/")) continue;
                    assertEquals(dtype, fields[3], "other storage evidence cannot qualify this artifact");
                    assertEquals(dtype, fields[10], "output storage must be exact");
                    assertEquals(dtype, fields[11], "compute domain must be exact");
                    assertEquals("1", fields[6], "source generation is not compiler success");
                    assertEquals("1", fields[7], "compiler success is not execution success");
                    assertEquals("1", fields[8], "repeated execution must observe real artifact reuse");
                    assertTrue(fields[2].startsWith("declarable/") || fields[2].startsWith("legacy/"));
                    assertFalse(fields[4].isEmpty());
                    observed.add(fields[12]);
                }
                assertFalse(observed.isEmpty(), "actual exact-typed artifact evidence required: " + report);
            } finally {
                if (input != parent) input.close();
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(enabled);
        }
    }
}
