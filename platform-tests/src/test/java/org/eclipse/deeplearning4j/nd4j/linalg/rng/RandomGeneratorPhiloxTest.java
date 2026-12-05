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
package org.eclipse.deeplearning4j.nd4j.linalg.rng;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.api.ops.random.custom.DistributionUniform;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.math.BigDecimal;
import java.math.BigInteger;
import java.util.Arrays;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The native RandomGenerator draws Philox4x32-10 blocks: the key is the root state and the counter
 * is (index, node state). Its earlier index hash read only the low 32 bits of each state and
 * correlated an element's consecutive sampler draws (-0.05), which biased Poisson and gamma
 * samples. Uniform fills now equal {@link PhiloxReference} bit for bit on every backend, whether
 * a seed argument or {@code Nd4j.getRandom()} sets the states.
 */
@Tag(TagNames.RNG)
@NativeTag
public class RandomGeneratorPhiloxTest extends BaseNd4jTestWithBackends {

    /** Random123's known-answer vectors for Philox4x32-10 hold for the reference. */
    @Test
    public void referenceMatchesKnownAnswers() {
        assertArrayEquals(new int[]{0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8},
                PhiloxReference.block(0, 0, 0, 0, 0, 0));
        assertArrayEquals(new int[]{0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd},
                PhiloxReference.block(-1, -1, -1, -1, -1, -1));
        assertArrayEquals(new int[]{0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1},
                PhiloxReference.block(0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344, 0xa4093822, 0x299f31d0));
    }

    /** A seeded randomuniform fill is the reference's draw at each index, in FLOAT and DOUBLE. */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void seededUniformIsPhilox(Nd4jBackend backend) {
        int length = 4099;
        for (long seed : new long[]{42L, 119L, 1L + (1L << 40), -7L}) {
            long root = PhiloxReference.seededRoot(seed);
            long node = PhiloxReference.seededNode(seed);
            float[] floats = seededUniform(DataType.FLOAT, length, seed).data().asFloat();
            double[] doubles = seededUniform(DataType.DOUBLE, length, seed).data().asDouble();
            for (int i = 0; i < length; i++) {
                assertEquals(Float.floatToIntBits(PhiloxReference.uniformFloat(root, node, i)),
                        Float.floatToIntBits(floats[i]), "seed " + seed + ", FLOAT index " + i);
                assertEquals(Double.doubleToLongBits(PhiloxReference.uniformDouble(root, node, i)),
                        Double.doubleToLongBits(doubles[i]), "seed " + seed + ", DOUBLE index " + i);
            }
        }
    }

    /** An unseeded uniform op draws at the states Nd4j.getRandom() holds, high bits included. */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void threadGeneratorStatesReachTheDraws(Nd4jBackend backend) {
        long root = 0x123456789abcdef0L;
        long node = 0x0fedcba987654321L;
        Nd4j.getRandom().setStates(root, node);
        int length = 257;
        INDArray out = Nd4j.create(DataType.FLOAT, length);
        Nd4j.exec(new DistributionUniform(Nd4j.createFromArray((long) length), out, 0.0, 1.0, DataType.FLOAT));
        float[] values = out.data().asFloat();
        for (int i = 0; i < length; i++) {
            assertEquals(Float.floatToIntBits(PhiloxReference.uniformFloat(root, node, i)),
                    Float.floatToIntBits(values[i]), "index " + i);
        }
    }

    /**
     * Nd4j.getRandom().setSeed(s) sets the states a seed argument s sets, so an unseeded op after it
     * draws what the seeded op draws. CPU and CUDA once sign-extended 0xdeadbeef into the node state.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void setSeedMatchesSeedArgument(Nd4jBackend backend) {
        long seed = 0x5eed0003L;
        Nd4j.getRandom().setSeed(seed);
        assertEquals(PhiloxReference.seededRoot(seed), Nd4j.getRandom().rootState());
        assertEquals(PhiloxReference.seededNode(seed), Nd4j.getRandom().nodeState());
        float[] unseeded = seededUniform(DataType.FLOAT, 1000, 0L).data().asFloat();
        float[] seeded = seededUniform(DataType.FLOAT, 1000, seed).data().asFloat();
        assertArrayEquals(seeded, unseeded);
    }

    /** Seeds that differ only above bit 31 must draw different streams; the hash must not ignore those bits. */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void highSeedBitsChangeTheStream(Nd4jBackend backend) {
        float[] low = seededUniform(DataType.FLOAT, 64, 5L).data().asFloat();
        float[] high = seededUniform(DataType.FLOAT, 64, 5L + (1L << 40)).data().asFloat();
        int equal = 0;
        for (int i = 0; i < low.length; i++) {
            if (low[i] == high[i]) equal++;
        }
        assertTrue(equal < 4, equal + " of 64 draws are equal");
    }

    /** Neighbouring draws of a stream are uncorrelated and uniform: within 5 standard errors. */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void neighbouringDrawsAreUncorrelated(Nd4jBackend backend) {
        int n = 1 << 20;
        float[] u = seededUniform(DataType.FLOAT, n, 123456789L).data().asFloat();
        double mean = 0;
        for (float v : u) mean += v;
        mean /= n;
        assertTrue(Math.abs(mean - 0.5) < 5 * Math.sqrt(1.0 / 12.0 / n), "mean " + mean);
        double bound = 5 / Math.sqrt(n);
        for (int lag = 1; lag <= 3; lag++) {
            double r = lagCorrelation(u, mean, lag);
            assertTrue(Math.abs(r) < bound, "lag-" + lag + " correlation " + r + " (bound " + bound + ")");
        }
    }

    /**
     * An integer uniform fill advances the generator by its element count, as a floating fill does, so
     * the next fill draws new values and a reseed reproduces them. CUDA's integer branch released its
     * generator without advancing it and repeated one fill on every call.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void integerUniformAdvancesLikeFloatingUniform(Nd4jBackend backend) {
        long root = 0x0123456789abcdefL;
        long node = 0x7edcba9876543210L;
        int length = 1031;
        Nd4j.getRandom().setStates(root, node);
        uniform(DataType.FLOAT, length, 0.0, 1.0, 0L);
        long advancedRoot = Nd4j.getRandom().rootState();
        long advancedNode = Nd4j.getRandom().nodeState();
        assertTrue(advancedNode != node, "a floating fill must advance the generator");

        for (DataType type : new DataType[]{DataType.INT32, DataType.INT64}) {
            Nd4j.getRandom().setStates(root, node);
            long[] first = uniform(type, length, 0.0, 1.0e6, 0L).data().asLong();
            assertEquals(advancedRoot, Nd4j.getRandom().rootState(), type + ": the fill must leave the root alone");
            assertEquals(advancedNode, Nd4j.getRandom().nodeState(),
                    type + ": the fill must advance the generator by its element count, as a floating fill does");
            long[] second = uniform(type, length, 0.0, 1.0e6, 0L).data().asLong();
            assertFalse(Arrays.equals(first, second), type + ": consecutive fills must draw new values");
            Nd4j.getRandom().setStates(root, node);
            assertArrayEquals(first, uniform(type, length, 0.0, 1.0e6, 0L).data().asLong(),
                    type + ": the same states must reproduce the fill");
        }
    }

    /**
     * An integer uniform fill from {@code from} to {@code to} is from plus the unit draw t times the
     * span |to - from|, truncated toward from, with t of the float type for 32 bits and narrower and
     * double for 64. Reversed bounds mirror the draw below from, as floating draws do. UINT32 and UINT64
     * once scaled the raw hash word instead, so their values left the range; a signed span past T's
     * maximum (the full INT32 range, INT64 from -9e18 to 9e18) overflowed T; and reversed unsigned
     * bounds wrapped. The full 32-bit spans round up to 2^32 in float, and the draw still stays below
     * to.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void integerUniformScalesTheUnitDrawIntoItsRange(Nd4jBackend backend) {
        Object[][] cases = {
                {DataType.INT32, -1000.0, 1.0e6},
                {DataType.INT32, -2147483648.0, 2147483647.0},
                {DataType.INT32, 1.0e6, -1000.0},
                {DataType.UINT32, 3.0e9, 4.2e9},
                {DataType.UINT32, 0.0, 4294967295.0},
                {DataType.UINT32, 4.2e9, 3.0e9},
                {DataType.INT64, -5.0e15, 7.0e15},
                {DataType.INT64, -9.0e18, 9.0e18},
                {DataType.INT64, 7.0e15, -5.0e15},
                {DataType.UINT64, 1.0e19, 1.8e19},
                {DataType.UINT64, 0.0, 0x1.fffffffffffffp63},
                {DataType.UINT64, 1.8e19, 1.0e19}};
        for (Object[] c : cases) {
            assertIntegerUniform((DataType) c[0], (double) c[1], (double) c[2]);
        }
    }

    /**
     * 8- and 16-bit fills over their whole range, both ways. Their span passes T's range at half the
     * span, where T(t (to - from)) converted an out-of-range float. Vulkan has no 8/16-bit integer
     * uniform and rejects it.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void narrowIntegerUniformCoversItsWholeRange(Nd4jBackend backend) {
        Object[][] cases = {
                {DataType.INT8, -128.0, 127.0},
                {DataType.INT8, 127.0, -128.0},
                {DataType.UINT8, 0.0, 255.0},
                {DataType.UINT8, 255.0, 0.0},
                {DataType.INT16, -32768.0, 32767.0},
                {DataType.INT16, 32767.0, -32768.0},
                {DataType.UINT16, 0.0, 65535.0},
                {DataType.UINT16, 65535.0, 0.0}};
        boolean vulkan = Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.VULKAN;
        for (Object[] c : cases) {
            DataType type = (DataType) c[0];
            double from = (double) c[1];
            double to = (double) c[2];
            if (vulkan) {
                assertThrows(RuntimeException.class, () -> uniform(type, 64, from, to, 977L),
                        type + ": Vulkan must reject an 8/16-bit integer uniform");
            } else {
                assertIntegerUniform(type, from, to);
            }
        }
    }

    private static void assertIntegerUniform(DataType type, double fromBound, double toBound) {
        int length = 2053;
        long seed = 977L;
        long root = PhiloxReference.seededRoot(seed);
        long node = PhiloxReference.seededNode(seed);
        BigInteger from = new BigDecimal(fromBound).toBigInteger();
        BigInteger to = new BigDecimal(toBound).toBigInteger();
        boolean ascending = to.compareTo(from) >= 0;
        BigInteger span = to.subtract(from).abs();
        BigInteger unsignedMask = BigInteger.ONE.shiftLeft(8 * type.width()).subtract(BigInteger.ONE);
        String range = type + " from " + from + " to " + to;
        long[] values = uniform(type, length, fromBound, toBound, seed).data().asLong();
        for (int i = 0; i < length; i++) {
            BigDecimal scaled = type.width() <= 4
                    ? new BigDecimal(PhiloxReference.uniformFloat(root, node, i) * span.floatValue())
                    : new BigDecimal(PhiloxReference.uniformDouble(root, node, i) * span.doubleValue());
            BigInteger offset = scaled.toBigInteger();
            BigInteger expected = ascending ? from.add(offset) : from.subtract(offset);
            BigInteger actual = BigInteger.valueOf(values[i]);
            if (!type.isSigned()) actual = actual.and(unsignedMask);
            assertEquals(expected, actual, range + ", index " + i);
            boolean inRange = ascending
                    ? actual.compareTo(from) >= 0 && actual.compareTo(to) < 0
                    : actual.compareTo(to) > 0 && actual.compareTo(from) <= 0;
            assertTrue(inRange, range + ", index " + i + ": " + actual + " is outside the range");
        }
    }

    private static INDArray seededUniform(DataType dataType, int length, long seed) {
        return uniform(dataType, length, 0.0, 1.0, seed);
    }

    private static INDArray uniform(DataType dataType, int length, double min, double max, long seed) {
        INDArray out = Nd4j.create(dataType, length);
        Nd4j.exec(DynamicCustomOp.builder("randomuniform")
                .addInputs(Nd4j.createFromArray((long) length))
                .addOutputs(out)
                .addFloatingPointArguments(min, max)
                .addIntegerArguments(dataType.toInt(), seed)
                .build());
        return out;
    }

    private static double lagCorrelation(float[] u, double mean, int lag) {
        double covariance = 0;
        double variance = 0;
        for (int i = 0; i < u.length; i++) {
            double d = u[i] - mean;
            variance += d * d;
            if (i + lag < u.length) covariance += d * (u[i + lag] - mean);
        }
        return covariance / variance;
    }

    @Override
    public char ordering() {
        return 'c';
    }
}
