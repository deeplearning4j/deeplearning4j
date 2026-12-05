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

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.random.custom.DistributionUniform;
import org.nd4j.linalg.factory.Nd4j;

import java.nio.ByteBuffer;
import java.util.Arrays;
import java.util.Collections;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;

/**
 * RUNTIME_STATE on the shared NVRTC/PTX JIT backend (JitGraphBackendCommon.cu jitBindRuntimeState /
 * jitExecuteSegment). A stateful dispatch's generator words are the device copy of the plan-bound
 * generator, leased on the launch stream, and the generator advances by
 * {@code kernelspec::runtimeStateAdvanceSteps} after the launch on that same stream, so it also
 * advances inside a captured graph.
 *
 * <p>Two consecutive post-freeze executions of {@code randomuniform}, with no reseed between them,
 * must draw different samples, each equal bit for bit to native's draw at the same position of the
 * stream (setSeed, then two eager executions). Each plan is also held to the lane's live coverage
 * verdict for the {@code randomuniform} row ({@link LaneUnderTest#coverageVerdict}): EMIT must
 * compile in the lane, DECLINE must not be compiled by it. The sequence must equal native's either
 * way.
 *
 * <p>CUDA only. Run from platform-tests with {@code -Dbackend.artifactId=nd4j-cuda-12.9
 * -Dtest=JitRuntimeStateAdvanceParityTest}.
 */
@Tag("dsp")
@DisplayName("NVRTC/PTX RUNTIME_STATE: consecutive draws advance the generator exactly as native")
public class JitRuntimeStateAdvanceParityTest {

    private static final long SEED = 42L;
    private static final double FROM = -2.0;
    private static final double TO = 3.0;
    // More than one block of the grid-stride launch, with an odd tail.
    private static final int SIZE = 4097;
    // The DSP lifecycle bound RandomFamilyRawBitParityTest and TritonLayoutRowParityTest use.
    private static final int MAX_LIFECYCLE_EXECUTIONS = 8;
    // DistributionUniform's op name, which is also its KernelSpec row and its audit name.
    private static final String ROW = "randomuniform";

    private boolean previousHelpers;
    private boolean previousDsp;
    private String previousDspProperty;

    @BeforeEach
    public void setUp() {
        previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        previousDspProperty = System.getProperty(ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED);
        System.setProperty(ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED, "true");
        InferenceSession.setDynamicShapePlanEnabled(true);
        // The native oracle uses the artifact-native implementation.
        Nd4j.getEnvironment().allowHelpers(false);
    }

    @AfterEach
    void restoreEnvironment() {
        Nd4j.getEnvironment().allowHelpers(previousHelpers);
        InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        if (previousDspProperty == null) System.clearProperty(ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED);
        else System.setProperty(ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED, previousDspProperty);
    }

    static Stream<Arguments> lanes() {
        return Stream.of(
                Arguments.of(LaneUnderTest.NVRTC, DataType.FLOAT),
                Arguments.of(LaneUnderTest.NVRTC, DataType.DOUBLE),
                Arguments.of(LaneUnderTest.PTX, DataType.FLOAT),
                Arguments.of(LaneUnderTest.PTX, DataType.DOUBLE));
    }

    @ParameterizedTest(name = "{0} randomuniform dtype={1}")
    @MethodSource("lanes")
    @DisplayName("randomuniform: two consecutive NVRTC/PTX draws differ and equal native's sequence")
    void testConsecutiveDrawsAdvanceLikeNative(LaneUnderTest lane, DataType dtype) {
        lane.requireRunnable();
        String context = lane.name() + " " + ROW + " dtype=" + dtype;

        long[] nativeFirst;
        long[] nativeSecond;
        try (INDArray shape = Nd4j.createFromArray(new long[]{SIZE});
             INDArray first = Nd4j.createUninitialized(dtype, SIZE);
             INDArray second = Nd4j.createUninitialized(dtype, SIZE)) {
            Nd4j.getRandom().setSeed(SEED);
            Nd4j.exec(new DistributionUniform(shape, first, FROM, TO, dtype));
            Nd4j.exec(new DistributionUniform(shape, second, FROM, TO, dtype));
            nativeFirst = rawBits(first, dtype);
            nativeSecond = rawBits(second, dtype);
        }
        assertFalse(Arrays.equals(nativeFirst, nativeSecond), context + ": native's consecutive draws must differ");

        SameDiff sd = SameDiff.create();
        try {
            sd.setGraphExecutionMode(lane.mode);
            SDVariable shape = sd.constant(Nd4j.createFromArray(new long[]{SIZE}));
            SDVariable out = new DistributionUniform(sd, shape, FROM, TO, dtype).outputVariable();
            sd.setOutputs(out.name());
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            Map<String, INDArray> none = Collections.emptyMap();

            // Lifecycle warm-ups draw too: restore the seeded entry state before each, so the
            // first execution that ran the lane's compiled kernel draws native's first sample.
            Nd4j.getRandom().setSeed(SEED);
            long root = Nd4j.getRandom().rootState();
            long node = Nd4j.getRandom().nodeState();
            sd.outputSingle(none, out.name());
            DspHandle handle = sd.dsp();
            DspPlanCompilation.requireCompiled(handle, context);
            INDArray first = DspPlanCompilation.executeUntilLaneExecuted(handle,
                    () -> Nd4j.getRandom().setStates(root, node),
                    () -> sd.outputSingle(none, out.name()), MAX_LIFECYCLE_EXECUTIONS, context);
            // The output may alias replay storage the next execution overwrites.
            long[] firstBits = rawBits(first, dtype);
            long[] secondBits = rawBits(sd.outputSingle(none, out.name()), dtype);

            String verdict = lane.coverageVerdict(ROW, dtype);
            lane.assertCoverageVerdict(handle, ROW, verdict, null, Collections.emptyList(),
                    DspDiagnostics.getJsonReport(), lane.coverageContext(context, ROW, dtype, verdict));
            assertArrayEquals(nativeFirst, firstBits, context + ": the first draw must equal native's first");
            assertArrayEquals(nativeSecond, secondBits,
                    context + ": the second draw (no reseed) must equal native's second -- the generator must "
                            + "advance by exactly native's draw count");
            assertFalse(Arrays.equals(firstBits, secondBits),
                    context + ": consecutive draws must differ -- the generator never advanced");
            assertEquals(0, handle.midExecutionCompileCount(),
                    context + ": the second draw must replay the compiled plan, not recompile it");
        } finally {
            sd.close();
        }
    }

    /** Storage bits of every element, read from a dense copy. */
    private static long[] rawBits(INDArray array, DataType dtype) {
        assertEquals(dtype, array.dataType(), "raw-bit dtype");
        int length = Math.toIntExact(array.length());
        long[] out = new long[length];
        try (INDArray dense = array.dup('c')) {
            ByteBuffer bytes = dense.data().asNio();
            int width = dtype.width();
            for (int i = 0; i < length; i++) {
                int offset = Math.multiplyExact(i, width);
                out[i] = width == 8 ? bytes.getLong(offset) : bytes.getInt(offset) & 0xffffffffL;
            }
        }
        return out;
    }
}
