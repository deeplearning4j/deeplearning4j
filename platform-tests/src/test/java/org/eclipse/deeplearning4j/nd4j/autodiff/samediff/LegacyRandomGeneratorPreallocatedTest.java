/*
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * See the NOTICE file distributed with this work for additional information
 * regarding copyright ownership.
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.parallel.Execution;
import org.junit.jupiter.api.parallel.ExecutionMode;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.random.BaseRandomOp;
import org.nd4j.linalg.api.ops.random.impl.BernoulliDistribution;
import org.nd4j.linalg.api.ops.random.impl.GaussianDistribution;
import org.nd4j.linalg.api.ops.random.impl.LogNormalDistribution;
import org.nd4j.linalg.api.ops.random.impl.TruncatedNormalDistribution;
import org.nd4j.linalg.api.ops.random.impl.UniformDistribution;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.util.Collections;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

@NativeTag
@Tag(TagNames.RNG)
@Execution(ExecutionMode.SAME_THREAD)
class LegacyRandomGeneratorPreallocatedTest {
    enum Generator { UNIFORM, GAUSSIAN, BERNOULLI, LOG_NORMAL, TRUNCATED_NORMAL }

    private static final long SEED = 20261053L;
    private static final long[] SHAPE = {3, 43};

    @ParameterizedTest
    @EnumSource(Generator.class)
    void zeroInputStaticOutputsPreserveEagerStream(Generator generator) {
        DataType dtype = Nd4j.defaultFloatingPointType();
        boolean dspWasEnabled = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = SameDiff.create()) {
            switch (generator) {
                case UNIFORM: sd.random().uniform("out", -1.0, 2.0, dtype, SHAPE); break;
                case GAUSSIAN: sd.random().normal("out", 0.5, 1.25, dtype, SHAPE); break;
                case BERNOULLI: sd.random().bernoulli("out", 0.35, dtype, SHAPE); break;
                case LOG_NORMAL: sd.random().logNormal("out", 0.5, 1.25, dtype, SHAPE); break;
                case TRUNCATED_NORMAL: sd.random().normalTruncated("out", 0.5, 1.25, dtype, SHAPE); break;
                default: throw new AssertionError(generator);
            }
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.output(Collections.emptyMap(), "out");
            DspHandle handle = sd.dsp();
            assertTrue(handle.isCompiled(), "Zero-input generator must execute a compiled native plan");
            NativeOps ops = NativeOpsHolder.getInstance().getDeviceNativeOps();
            assertEquals(1, ops.getPlanNumSlots(handle.getNativePlanHandle()));
            int[] inputs = new int[1];
            int[] outputs = new int[1];
            assertEquals(0, ops.getPlanSlotIOCounts(handle.getNativePlanHandle(), 0, inputs, outputs));
            assertEquals(0, inputs[0], "This must exercise input == nullptr in LegacyRandomOp");
            assertEquals(1, outputs[0]);

            Nd4j.getRandom().setSeed(SEED);
            try (INDArray expectedFirst = eagerArray(generator, dtype);
                 INDArray expectedSecond = eagerArray(generator, dtype)) {
                Nd4j.getRandom().setSeed(SEED);
                try (INDArray first = sampleArray(sd, dtype);
                     INDArray second = sampleArray(sd, dtype)) {
                    LaneUnderTest lane = LaneUnderTest.owningLane(handle.segmentCompiledBackend(0));
                    List<String> rows = Collections.singletonList(rowName(generator));
                    if (lane != null) {
                        KernelCatalogComparison.assertLaneMatchesNative(lane, rows,
                                generator + " first draw", expectedFirst, first);
                        KernelCatalogComparison.assertLaneMatchesNative(lane, rows,
                                generator + " second draw", expectedSecond, second);
                    } else {
                        KernelCatalogComparison.assertBitExact(generator + " first draw", expectedFirst, first);
                        KernelCatalogComparison.assertBitExact(generator + " second draw", expectedSecond, second);
                    }
                    Nd4j.getRandom().setSeed(SEED);
                    try (INDArray reseeded = sampleArray(sd, dtype)) {
                        assertArrayEquals(first.data().asDouble(), reseeded.data().asDouble(),
                                "Reseeding must reproduce the first draw");
                    }
                }
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(dspWasEnabled);
        }
    }

    private static String rowName(Generator generator) {
        switch (generator) {
            case UNIFORM: return "random/UniformDistribution";
            case GAUSSIAN: return "random/GaussianDistribution";
            case BERNOULLI: return "random/BernoulliDistribution";
            case LOG_NORMAL: return "random/LogNormalDistribution";
            case TRUNCATED_NORMAL: return "random/TruncatedNormalDistribution";
            default: throw new AssertionError(generator);
        }
    }

    private static INDArray sampleArray(SameDiff sd, DataType dtype) {
        INDArray borrowed = sd.output(Collections.emptyMap(), "out").get("out");
        assertArrayEquals(SHAPE, borrowed.shape());
        assertEquals(dtype, borrowed.dataType());
        return borrowed.dup();
    }

    private static INDArray eagerArray(Generator generator, DataType dtype) {
        try (INDArray z = Nd4j.createUninitialized(dtype, SHAPE)) {
            BaseRandomOp op;
            switch (generator) {
                case UNIFORM: op = new UniformDistribution(z, -1.0, 2.0); break;
                case GAUSSIAN: op = new GaussianDistribution(z, 0.5, 1.25); break;
                case BERNOULLI: op = new BernoulliDistribution(z, 0.35); break;
                case LOG_NORMAL: op = new LogNormalDistribution(z, 0.5, 1.25); break;
                case TRUNCATED_NORMAL: op = new TruncatedNormalDistribution(z, 0.5, 1.25); break;
                default: throw new AssertionError(generator);
            }
            Nd4j.getExecutioner().exec(op, Nd4j.getRandom());
            return z.dup();
        }
    }
}
