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
 *  *  SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.random.impl.Choice;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Arrays;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;

/**
 * random_shuffle (ConstantGenRngKind::PERMUTATION) and choice (ConstantGenRngKind::CHOICE) run
 * under the real {@code nd4j-vulkan} backend, following {@code EinsumTrsmLaneParityTest}'s own
 * Vulkan harness pattern exactly: Vulkan device/pipeline selection is process-wide
 * ({@code -Dbackend.artifactId=nd4j-vulkan -Ptest-vulkan}), not a per-test
 * {@code setGraphExecutionMode} the way the CUDA JIT lanes in
 * {@code RandomFamilyRawBitParityTest} are, so this class never calls it -- the active backend
 * decides which lane a compiled DSP segment lands on. Both rows are ONE generated program on every
 * lane (kernelspec/PermutationTemplates.h scheduled by RandomStageHooks.cpp for random_shuffle,
 * RandomGenerationContract.h's CHOICE repeat-loop search for choice): the program native CPU/CUDA
 * eager runs and the CUDA JIT lanes compile (RandomFamilyRawBitParityTest's own NVRTC/PTX/Triton
 * tests), so this suite asserts the SAME bit-exact parity those tests assert, scoped to the Vulkan
 * lane only.
 *
 * <p>random_shuffle's program is staged on this lane: an iota over the rows, the level passes of
 * PermutationTemplates.h (every loop sliced across stages, so no dispatch outlives the device's
 * submission watchdog whatever the row count), a snapshot of the input and the gather of its rows
 * over one INT64 index scratch. Every random_shuffle case below holds the plan to the lane's
 * coverage verdict (never DECLINE: the lane compiles the program or, for a storage its device cannot
 * compute, supplies the native op), runs the plan until its compiled segment executed and compares
 * the result with native bit for bit -- for one chunk (power 0) and for several merge levels
 * (power 2), in place and out of place, for empty, rank-0 and one-row inputs -- and asserts the
 * generator advanced by PermutationPlan::steps(). A call the lane takes must also have compiled in a
 * Vulkan segment: every segment's backend is Vulkan and the op's audit entry is compiled, not native
 * handled ({@code RandomFamilyRawBitParityTest.assertRngCompiled}), which needs no
 * {@code DspDiagnostics} capture; {@code LaneUnderTest.VULKAN.assertEmittedInLane} does, so this
 * suite does not use it.
 */
class VulkanRandomShuffleChoiceParityTest {

    private static final long SEED = 4242L;
    private static final String ROW = RandomFamilyRawBitParityTest.PERMUTATION_ROW;

    /** One random_shuffle of a placeholder of {@code shape}, planned by the active Vulkan backend. */
    private static SameDiff randomShuffleGraph(DataType dtype, long... shape) {
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.placeHolder("input", dtype, shape);
        SDVariable out = RandomFamilyRawBitParityTest.randomShuffleOp(sd, input, dtype);
        sd.setOutputs(out.name());
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        return sd;
    }

    /** The lane does not decline the permutation: its coverage cell for {@code dtype} is its own compiled
     *  emission or, for a storage its device cannot compute, a native supply. */
    private static void assertVulkanDoesNotDecline(DataType dtype, String context) {
        String verdict = LaneUnderTest.VULKAN.coverageVerdict(ROW, dtype);
        assertNotEquals("DECLINE", verdict, LaneUnderTest.VULKAN.coverageContext(context, ROW, dtype, verdict)
                + ": the generated permutation program is the lane's to compile");
    }

    /** A call the lane takes compiled in a Vulkan segment. */
    private static void assertRanUnderVerdict(SameDiff sd, DataType dtype, String context) {
        if (LaneUnderTest.VULKAN.takes(ROW, dtype)) {
            RandomFamilyRawBitParityTest.assertRngCompiled(sd, ROW, context);
        }
    }

    /** {@code rows} rows of {@code trailing} elements, once through native and once through the plan. */
    private static void assertRandomShuffleBitExact(DataType dtype, long rows, long trailing) {
        String context = "random_shuffle Vulkan dtype=" + dtype + " rows=" + rows;
        assertVulkanDoesNotDecline(dtype, context);
        try (SameDiff sd = randomShuffleGraph(dtype, RandomFamilyRawBitParityTest.shuffleShape(rows, trailing));
             INDArray nativeInput = RandomFamilyRawBitParityTest.shuffleInput(dtype, rows, trailing);
             INDArray planInput = RandomFamilyRawBitParityTest.shuffleInput(dtype, rows, trailing)) {
            Nd4j.getRandom().setSeed(SEED);
            long[] expectedBits = RandomFamilyRawBitParityTest.nativeShuffleBits(nativeInput, dtype);

            SDVariable out = sd.getVariable(sd.outputs().get(0));
            Nd4j.getRandom().setSeed(SEED);
            long entryRoot = Nd4j.getRandom().rootState();
            long entryNode = Nd4j.getRandom().nodeState();
            INDArray compiled = RandomFamilyRawBitParityTest.executeCompiled(sd, out, Map.of("input", planInput), context);
            RandomFamilyRawBitParityTest.assertDeterministic(expectedBits,
                    RandomFamilyRawBitParityTest.rawBitSignature(compiled, dtype), context);
            RandomFamilyRawBitParityTest.assertRowsPermuted(planInput, compiled, dtype, trailing, context);
            RandomFamilyRawBitParityTest.assertGeneratorAdvanced(entryRoot, entryNode, rows, 1, context);
            assertRanUnderVerdict(sd, dtype, context);
        }
    }

    /** Three executions of one chunk with no reseed: each is native's own next draw, the generator moving by
     *  PermutationPlan::steps() per execution. */
    private static void assertRandomShuffleStateAdvance(DataType dtype) {
        final long rows = 64;
        final long trailing = 3;
        String context = "random_shuffle Vulkan dtype=" + dtype + " state advance";
        assertVulkanDoesNotDecline(dtype, context);
        try (SameDiff sd = randomShuffleGraph(dtype, rows, trailing);
             INDArray nativeInput = RandomFamilyRawBitParityTest.shuffleInput(dtype, rows, trailing);
             INDArray planInput = RandomFamilyRawBitParityTest.shuffleInput(dtype, rows, trailing)) {
            Nd4j.getRandom().setSeed(SEED);
            long[][] expectedBits = new long[3][];
            for (int draw = 0; draw < expectedBits.length; draw++) {
                expectedBits[draw] = RandomFamilyRawBitParityTest.nativeShuffleBits(nativeInput, dtype);
            }

            SDVariable out = sd.getVariable(sd.outputs().get(0));
            Map<String, INDArray> inputs = Map.of("input", planInput);
            Nd4j.getRandom().setSeed(SEED);
            long entryRoot = Nd4j.getRandom().rootState();
            long entryNode = Nd4j.getRandom().nodeState();
            long[] previousBits = null;
            for (int execution = 1; execution <= expectedBits.length; execution++) {
                String step = context + " execution " + execution;
                INDArray compiled = execution == 1
                        ? RandomFamilyRawBitParityTest.executeCompiled(sd, out, inputs, step)
                        : sd.outputSingle(inputs, out.name());
                long[] bits = RandomFamilyRawBitParityTest.rawBitSignature(compiled, dtype);
                RandomFamilyRawBitParityTest.assertRowsPermuted(planInput, compiled, dtype, trailing, step);
                RandomFamilyRawBitParityTest.assertDeterministic(expectedBits[execution - 1], bits,
                        step + " must match native's own draw " + execution);
                if (previousBits != null) {
                    assertFalse(Arrays.equals(previousBits, bits),
                            step + " repeated the previous draw; the generator state did not advance");
                }
                RandomFamilyRawBitParityTest.assertGeneratorAdvanced(entryRoot, entryNode, rows, execution, step);
                previousBits = bits;
            }
            assertRanUnderVerdict(sd, dtype, context);
        }
    }

    /** Native shuffles an array in place from a snapshot of it and draws what it draws into a fresh output; the
     *  plan returns those rows and leaves the array it was given as it found it. */
    private static void assertRandomShuffleInPlace(DataType dtype) {
        final long rows = 64;
        final long trailing = 3;
        String context = "random_shuffle Vulkan dtype=" + dtype + " in place";
        assertVulkanDoesNotDecline(dtype, context);
        try (SameDiff sd = randomShuffleGraph(dtype, rows, trailing);
             INDArray nativeInput = RandomFamilyRawBitParityTest.shuffleInput(dtype, rows, trailing);
             INDArray planInput = RandomFamilyRawBitParityTest.shuffleInput(dtype, rows, trailing)) {
            Nd4j.getRandom().setSeed(SEED);
            long[] inPlaceBits = RandomFamilyRawBitParityTest.nativeInPlaceShuffleBits(nativeInput, dtype);
            Nd4j.getRandom().setSeed(SEED);
            RandomFamilyRawBitParityTest.assertDeterministic(
                    RandomFamilyRawBitParityTest.nativeShuffleBits(nativeInput, dtype), inPlaceBits,
                    context + ": native in place against out of place");

            long[] inputBits = RandomFamilyRawBitParityTest.rawBitSignature(planInput, dtype);
            SDVariable out = sd.getVariable(sd.outputs().get(0));
            Nd4j.getRandom().setSeed(SEED);
            long entryRoot = Nd4j.getRandom().rootState();
            long entryNode = Nd4j.getRandom().nodeState();
            INDArray compiled = RandomFamilyRawBitParityTest.executeCompiled(sd, out, Map.of("input", planInput), context);
            RandomFamilyRawBitParityTest.assertDeterministic(inPlaceBits,
                    RandomFamilyRawBitParityTest.rawBitSignature(compiled, dtype), context);
            RandomFamilyRawBitParityTest.assertRowsPermuted(planInput, compiled, dtype, trailing, context);
            RandomFamilyRawBitParityTest.assertDeterministic(inputBits,
                    RandomFamilyRawBitParityTest.rawBitSignature(planInput, dtype),
                    context + ": the plan must leave the array it was given as it found it");
            RandomFamilyRawBitParityTest.assertGeneratorAdvanced(entryRoot, entryNode, rows, 1, context);
            assertRanUnderVerdict(sd, dtype, context);
        }
    }

    /** Inputs whose permutation has fewer than two rows are copied and draw nothing. */
    private static void assertRandomShuffleFewerThanTwoRows(DataType dtype) {
        for (long[] shape : RandomFamilyRawBitParityTest.PERMUTATION_FEWER_THAN_TWO_ROWS) {
            final long rows = shape.length == 0 ? 1 : shape[0];
            String context = "random_shuffle Vulkan dtype=" + dtype + " shape=" + Arrays.toString(shape);
            assertVulkanDoesNotDecline(dtype, context);
            try (SameDiff sd = randomShuffleGraph(dtype, shape);
                 INDArray nativeInput = RandomFamilyRawBitParityTest.degenerateShuffleInput(dtype, shape);
                 INDArray planInput = RandomFamilyRawBitParityTest.degenerateShuffleInput(dtype, shape)) {
                Nd4j.getRandom().setSeed(SEED);
                long entryRoot = Nd4j.getRandom().rootState();
                long entryNode = Nd4j.getRandom().nodeState();
                long[] expectedBits;
                try (INDArray nativeOut = RandomFamilyRawBitParityTest.nativeRandomShuffle(nativeInput, dtype)) {
                    assertArrayEquals(shape, nativeOut.shape(), context + ": native keeps the input's extents");
                    expectedBits = RandomFamilyRawBitParityTest.rawBitSignature(nativeOut, dtype);
                }
                RandomFamilyRawBitParityTest.assertGeneratorAdvanced(entryRoot, entryNode, rows, 1,
                        context + " (native)");

                SDVariable out = sd.getVariable(sd.outputs().get(0));
                Nd4j.getRandom().setStates(entryRoot, entryNode);
                INDArray compiled = RandomFamilyRawBitParityTest.executeCompiled(sd, out, Map.of("input", planInput),
                        context);
                assertArrayEquals(shape, compiled.shape(), context + ": the plan keeps the input's extents");
                RandomFamilyRawBitParityTest.assertDeterministic(expectedBits,
                        RandomFamilyRawBitParityTest.rawBitSignature(compiled, dtype), context);
                RandomFamilyRawBitParityTest.assertGeneratorAdvanced(entryRoot, entryNode, rows, 1, context);
                assertRanUnderVerdict(sd, dtype, context);
            }
        }
    }

    @ParameterizedTest(name = "random_shuffle Vulkan one chunk, dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16", "INT", "LONG", "BOOL"})
    void randomShuffleVulkanBitExact(DataType dtype) {
        LaneUnderTest.VULKAN.requireRunnable();
        assertRandomShuffleBitExact(dtype, 64, 3);
    }

    @ParameterizedTest(name = "random_shuffle Vulkan several merge levels, dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16", "INT", "LONG", "BOOL"})
    void randomShuffleVulkanBitExactLarge(DataType dtype) {
        LaneUnderTest.VULKAN.requireRunnable();
        assertRandomShuffleBitExact(dtype, RandomFamilyRawBitParityTest.PERMUTATION_LARGE_ROWS, 1);
    }

    @ParameterizedTest(name = "random_shuffle Vulkan state advance, dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16", "INT", "LONG", "BOOL"})
    void randomShuffleVulkanStateAdvance(DataType dtype) {
        LaneUnderTest.VULKAN.requireRunnable();
        assertRandomShuffleStateAdvance(dtype);
    }

    @ParameterizedTest(name = "random_shuffle Vulkan in place, dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16", "INT", "LONG", "BOOL"})
    void randomShuffleVulkanInPlace(DataType dtype) {
        LaneUnderTest.VULKAN.requireRunnable();
        assertRandomShuffleInPlace(dtype);
    }

    @ParameterizedTest(name = "random_shuffle Vulkan fewer than two rows, dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16", "INT", "LONG", "BOOL"})
    void randomShuffleVulkanFewerThanTwoRows(DataType dtype) {
        LaneUnderTest.VULKAN.requireRunnable();
        assertRandomShuffleFewerThanTwoRows(dtype);
    }

    @ParameterizedTest(name = "choice Vulkan dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE"})
    void choiceVulkanBitExact(DataType dtype) {
        LaneUnderTest.VULKAN.requireRunnable();
        final int size = 8;
        try (SameDiff sd = SameDiff.create();
             INDArray nativeSource = Nd4j.linspace(0.0, (double) (size - 1), size, dtype);
             INDArray nativeProbs = Nd4j.ones(dtype, size)) {
            Nd4j.getRandom().setSeed(4343L);
            INDArray nativeOut = Nd4j.createUninitialized(dtype, size);
            Nd4j.getExecutioner().exec(new Choice(nativeSource, nativeProbs, nativeOut), Nd4j.getRandom());

            SDVariable source = sd.placeHolder("source", dtype, size);
            SDVariable probs = sd.placeHolder("probs", dtype, size);
            SDVariable out = new Choice(sd, source, probs).outputVariable();
            sd.setOutputs(out.name());
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            Nd4j.getRandom().setSeed(4343L);
            try (INDArray compiledSource = Nd4j.linspace(0.0, (double) (size - 1), size, dtype);
                 INDArray compiledProbs = Nd4j.ones(dtype, size)) {
                Map<String, INDArray> inputs = Map.of("source", compiledSource, "probs", compiledProbs);
                INDArray compiled = sd.outputSingle(inputs, out.name());
                assertArrayEquals(nativeOut.dup('c').data().asDouble(), compiled.dup('c').data().asDouble(), "choice Vulkan dtype=" + dtype);
            }
            nativeOut.close();
        }
    }
}
