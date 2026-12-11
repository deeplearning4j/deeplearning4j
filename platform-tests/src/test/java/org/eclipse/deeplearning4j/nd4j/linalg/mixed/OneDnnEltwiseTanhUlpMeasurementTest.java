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
package org.eclipse.deeplearning4j.nd4j.linalg.mixed;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.function.Supplier;
import java.util.stream.Stream;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.TranscendentalUlp;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.TanhDerivative;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Tanh;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

/**
 * How far the EAGER oneDNN eltwise {@code tanh} and {@code tanh_bp} rows (onednnOps.cpp activationRow /
 * activationGradientRow, executed by onednnPrimitives.cpp) sit from native: the measurement the ONEDNN_ELTWISE TANH
 * figure in {@code TranscendentalUlpBounds.h} and the trusted bands of onednnPrimitives.cpp's tanh fix-ups are
 * declared from. oneDNN evaluates tanh with its JIT injector (tanh_compute_vector_fwd: x below |x| = 4.2286e-4, a
 * polynomial in between, +-1 above 9.0109, +-1 for NaN) and the gradient as dLdz * (1 - t^2) from src
 * (eltwise_tanh, use_dst = false), so no figure is evidence until this test has measured it.
 *
 * <p>The reference is native as built, the same op with helpers off: {@code tanhf} for the forward
 * (platformmath.h p_tanh, a 16-bit value through float then rounded), {@code y * (1 - th * th)} in the storage type
 * for the gradient (legacy_helper.cpp tanhDerivative_).
 *
 * <p>The domain is exhaustive:
 * <ul>
 *   <li>FLOAT: every one of the 2^32 bit patterns, chunked by binade (index {@code sign * 256 + exponent} in
 *       [0, 511], 2^23 patterns, run as two blocks of 2^22). {@code -Donednn.tanh.binades} selects the chunk:
 *       {@code <a>-<b>}, one index, or {@code all}. Without it the FLOAT probe runs the edge set only.</li>
 *   <li>HALF and BFLOAT16: all 65,536 bit patterns, each as the exact value it holds.</li>
 *   <li>The gradient sweeps x over the same domain at each of a fixed set of dLdz values per dtype: one, a negative
 *       non-power-of-two, a tiny normal, a subnormal and the dtype's largest finite magnitude scale.</li>
 * </ul>
 * {@code -Donednn.tanh.direction=forward|backward|both} (default both) splits the run.
 *
 * <p>Each (direction, dtype, dLdz, binade) prints or appends one {@code ONEDNN_ELTWISE_TANH_ULP} line to
 * {@code -Donednn.tanh.report} (default: {@code onednn-eltwise-tanh-ulp.txt} in the batch's log directory, see
 * {@link #reportPath()}): the element count, the finite
 * pairs measured, the largest ULP distance on the output dtype's lattice (normal and subnormal results apart, each
 * with its argument), the largest distance in each sixteenth of the binade (the resolution a band edge such as
 * |x| = 1.146 is read at), a histogram, and the special outcomes (one-sided NaN, NaN payload, infinity, flush,
 * signed zero), which are counted and itemised, never measured. Those must be native's exactly, except a NaN's
 * payload and sign: tanh is VALUE_COMPUTE (ADR-0154 Rule 1, 2026-11-28), so a differing NaN payload is reported
 * and never counted as a special.
 *
 * <p>The mode. A native fix-up in onednnPrimitives.cpp may rewrite cells after the vendor ran. A NaN sentinel tells
 * which product this run sees: the injector returns +-1 for NaN, native returns NaN, so a NaN result means a fix-up
 * owns the cell. {@code mode=RAW} lines are the injector's own distance, the evidence a band or figure is declared
 * from. {@code mode=FIXED_UP} lines are the shipped product's distance: there the specials must be zero and no finite
 * pair may exceed the declared ONEDNN_ELTWISE tanh figure.
 *
 * <pre>
 *   bash tools/agent-workflow/run_test_batch.sh nd4j-native onednn-tanh-0 \
 *       --define onednn.tanh.binades=0-127 --define onednn.tanh.direction=forward \
 *       -- OneDnnEltwiseTanhUlpMeasurementTest
 * </pre>
 */
@Isolated("Changes the process-wide vendor-helper switch and op timing")
class OneDnnEltwiseTanhUlpMeasurementTest {

    private static final String REPORT_MARKER = "ONEDNN_ELTWISE_TANH_ULP";
    static final String BINADES_PROPERTY = "onednn.tanh.binades";
    static final String DIRECTION_PROPERTY = "onednn.tanh.direction";
    static final String REPORT_PROPERTY = "onednn.tanh.report";
    private static final String REPORT_FILE = "onednn-eltwise-tanh-ulp.txt";
    private static final String RESULTS_DIR_PROPERTY = "dl4j.test.results.dir";
    private static final String EVALUATOR = "ONEDNN_ELTWISE";
    private static final String OP_TOKEN = "tanh";
    private static final DataType[] DTYPES = {DataType.FLOAT, DataType.HALF, DataType.BFLOAT16};

    private static final int BINADE_COUNT = 512;
    private static final int MANTISSA_COUNT = 1 << 23;
    private static final int BLOCK = 1 << 22;
    private static final int SIXTEENTHS = 16;
    private static final int SPECIAL_PAIR_LIMIT = 16;

    /** Positive edges; each is also run negated. */
    private static final float[] POSITIVE_EDGES = {
            0.0f, Float.MIN_VALUE, Float.intBitsToFloat(0x007FFFFF), Float.MIN_NORMAL, 1e-30f, 1e-7f, 0x1.0p-12f,
            // the injector's identity band edge
            Math.nextDown(4.2286e-4f), 4.2286e-4f, Math.nextUp(4.2286e-4f), 1e-3f, 0.1f, 0.5f,
            // the gradient's candidate kappa band edge
            Math.nextDown(1.146f), 1.146f, Math.nextUp(1.146f), 1.0f, 2.0f, 4.0f,
            // the injector's saturation point and the fix-up's trusted floor
            Math.nextDown(9.0109f), 9.0109f, Math.nextUp(9.0109f), 9.5f, Math.nextDown(10.0f), 10.0f, 20.0f, 88.0f,
            Float.MAX_VALUE, Float.POSITIVE_INFINITY, Float.NaN, Float.intBitsToFloat(0x7FC00001)};

    /** One measured direction, named by the declarable whose timing row proves the helper ran. */
    enum Direction {
        FORWARD("tanh"),
        BACKWARD("tanh_bp");

        final String opName;

        Direction(String opName) {
            this.opName = opName;
        }

        /** A fresh output each call; tanh_bp's is explicit, since TanhDerivative wraps a null output as-is. */
        INDArray exec(INDArray x, INDArray gradient) {
            // Tanh is a legacy transform Op, so Nd4j.exec returns its one output; TanhDerivative is a custom op.
            return this == FORWARD ? Nd4j.exec(new Tanh(x, null))
                    : Nd4j.exec(new TanhDerivative(x, gradient, x.ulike()))[0];
        }

        boolean selected() {
            final String value = System.getProperty(DIRECTION_PROPERTY, "both").trim().toLowerCase();
            if (value.equals("both") || value.isEmpty()) return true;
            if (!value.equals("forward") && !value.equals("backward")) {
                fail(DIRECTION_PROPERTY + " must be forward, backward or both, got " + value);
            }
            return value.equals(name().toLowerCase());
        }

        @Override
        public String toString() {
            return opName;
        }
    }

    /** Which product the vendor path returns: the injector's own value, or a native fix-up's. */
    enum Mode {
        RAW,
        FIXED_UP
    }

    private boolean prepared;
    private boolean previousHelpers;

    @BeforeEach
    void setUp() {
        assumeTrue(Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), "HAVE_ONEDNN"),
                "this build was not compiled with HAVE_ONEDNN");
        previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        prepared = true;
    }

    @AfterEach
    void tearDown() {
        if (!prepared) return;
        Nd4j.getEnvironment().allowHelpers(previousHelpers);
        prepared = false;
    }

    static Stream<Arguments> cases() {
        final List<Arguments> cases = new ArrayList<>();
        for (Direction direction : Direction.values()) {
            for (DataType dtype : DTYPES) cases.add(Arguments.of(direction, dtype));
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0} {1}")
    @MethodSource("cases")
    void measureAgainstNative(Direction direction, DataType dtype) {
        assumeTrue(direction.selected(), direction + " is not selected by " + DIRECTION_PROPERTY);
        final TranscendentalUlp.Declared declared =
                TranscendentalUlp.declared(EVALUATOR, OP_TOKEN, dtype, inventoryReport());
        final Mode mode = detectMode(direction, dtype);
        for (double gradient : gradients(direction, dtype)) {
            if (dtype != DataType.FLOAT) {
                measureSixteenBit(direction, dtype, gradient, mode, declared);
                continue;
            }
            final int[] range = binadeRange();
            if (range == null) {
                measureFloatEdges(direction, gradient, mode, declared);
                continue;
            }
            final float[] block = new float[BLOCK];
            for (int binade = range[0]; binade <= range[1]; binade++) {
                final Tally tally = new Tally(DataType.FLOAT);
                for (int start = 0; start < MANTISSA_COUNT; start += BLOCK) {
                    fillBinadeBlock(binade, start, block);
                    runFloat(direction, block, gradient, tally, true, binadeName(binade));
                }
                report(direction, DataType.FLOAT, gradient, binadeName(binade), mode, declared, tally, false);
            }
        }
    }

    // ── the mode ────────────────────────────────────────────────────────────────────────────────

    /**
     * RAW when the vendor path returns a non-NaN value for x = NaN (the injector's +-1, or the gradient's
     * dLdz * (1 - 1)); FIXED_UP when it returns NaN, native's value, so a fix-up owns the cell. A dtype the host's
     * oneDNN rows do not run has no vendor product to measure.
     */
    private static Mode detectMode(Direction direction, DataType dtype) {
        final INDArray x = array(new double[] {Double.NaN}, dtype);
        final INDArray gradient = array(new double[] {1.0}, dtype);
        final INDArray[] out = new INDArray[1];
        final boolean ran = withHelpers(true, () -> direction == Direction.FORWARD
                ? HelperEngineTiming.legacyHelperRanOn(HelperEngineTiming.ONEDNN,
                        () -> out[0] = direction.exec(x.dup(), gradient.dup()))
                : HelperEngineTiming.observe(direction.opName,
                        () -> out[0] = direction.exec(x.dup(), gradient.dup())).ranOn(HelperEngineTiming.ONEDNN));
        assumeTrue(ran, direction + "/" + dtype + ": the oneDNN helper does not run this row on this host, so there "
                + "is no vendor product to measure");
        final double sentinel = out[0].castTo(DataType.FLOAT).getDouble(0);
        final Mode mode = Double.isNaN(sentinel) ? Mode.FIXED_UP : Mode.RAW;
        System.out.println(REPORT_MARKER + "_MODE direction=" + direction + " dtype=" + dtype + " mode=" + mode
                + " nanSentinel=" + sentinel + " report=" + reportPath().toAbsolutePath());
        return mode;
    }

    // ── the domain ──────────────────────────────────────────────────────────────────────────────

    /** The dLdz values the gradient sweeps x at, each exact in {@code dtype}; the forward has one dummy entry. */
    private static double[] gradients(Direction direction, DataType dtype) {
        if (direction == Direction.FORWARD) return new double[] {1.0};
        switch (dtype) {
            case HALF:
                return new double[] {1.0, -0.75, 0x1.0p-14, 0x1.0p-20, 65504.0};
            case BFLOAT16:
                return new double[] {1.0, -0.75, 0x1.0p-100, 0x1.0p-130, Float.intBitsToFloat(0x7F7F0000)};
            default:
                return new double[] {1.0, -0.75, 0x1.0p-100, 0x1.0p-130, 3.0e38, Float.MAX_VALUE};
        }
    }

    /** The selected binade range [from, to], or {@code null} when the property is unset (edges only). */
    private static int[] binadeRange() {
        final String value = System.getProperty(BINADES_PROPERTY, "").trim();
        if (value.isEmpty()) return null;
        if (value.equals("all")) return new int[] {0, BINADE_COUNT - 1};
        final int dash = value.indexOf('-');
        final int from = Integer.parseInt(dash < 0 ? value : value.substring(0, dash).trim());
        final int to = dash < 0 ? from : Integer.parseInt(value.substring(dash + 1).trim());
        if (from < 0 || to >= BINADE_COUNT || from > to) {
            fail(BINADES_PROPERTY + " must be <a>-<b>, <n> or all over [0, " + (BINADE_COUNT - 1) + "], got " + value);
        }
        return new int[] {from, to};
    }

    /** The patterns of binade {@code binade} whose mantissas are {@code [start, start + block.length)}. */
    private static void fillBinadeBlock(int binade, int start, float[] block) {
        final int head = ((binade >>> 8) << 31) | ((binade & 0xFF) << 23);
        for (int i = 0; i < block.length; i++) block[i] = Float.intBitsToFloat(head | (start + i));
    }

    private static String binadeName(int binade) {
        return "binade" + binade + "(sign=" + (binade >>> 8) + ",exponent=" + (binade & 0xFF) + ")";
    }

    private static INDArray array(double[] values, DataType dtype) {
        return Nd4j.createFromArray(values).castTo(dtype);
    }

    private static INDArray filled(long length, double value, DataType dtype) {
        return Nd4j.createUninitialized(dtype, length).assign(value);
    }

    // ── the runs ────────────────────────────────────────────────────────────────────────────────

    private static <T> T withHelpers(boolean helpers, Supplier<T> body) {
        final Environment env = Nd4j.getEnvironment();
        final boolean previous = env.helpersAllowed();
        env.allowHelpers(helpers);
        try {
            return body.get();
        } finally {
            env.allowHelpers(previous);
        }
    }

    /** The vendor path's result; the oneDNN helper must have run the call. */
    private static INDArray vendorRun(Direction direction, INDArray x, INDArray gradient, String context) {
        final INDArray[] out = new INDArray[1];
        final boolean ran = withHelpers(true, () -> direction == Direction.FORWARD
                ? HelperEngineTiming.legacyHelperRanOn(HelperEngineTiming.ONEDNN,
                        () -> out[0] = direction.exec(x.dup(), gradient == null ? null : gradient.dup()))
                : HelperEngineTiming.observe(direction.opName,
                        () -> out[0] = direction.exec(x.dup(), gradient == null ? null : gradient.dup()))
                        .ranOn(HelperEngineTiming.ONEDNN));
        assertTrue(ran, context + ": the oneDNN helper did not run " + direction.opName
                + " after it ran the mode sentinel; the measurement would compare native with native");
        return out[0];
    }

    private static INDArray nativeRun(Direction direction, INDArray x, INDArray gradient) {
        return withHelpers(false, () -> direction.exec(x.dup(), gradient == null ? null : gradient.dup()));
    }

    private static void runFloat(Direction direction, float[] xs, double gradient, Tally tally, boolean bySixteenth,
                                 String context) {
        final INDArray x = Nd4j.createFromArray(xs);
        final INDArray g = direction == Direction.BACKWARD ? filled(xs.length, gradient, DataType.FLOAT) : null;
        final float[] expected = nativeRun(direction, x, g).castTo(DataType.FLOAT).dup('c').data().asFloat();
        final float[] actual = vendorRun(direction, x, g, context).castTo(DataType.FLOAT).dup('c').data().asFloat();
        for (int i = 0; i < xs.length; i++) {
            final int bits = Float.floatToRawIntBits(xs[i]);
            tally.addFloat(bits, Float.floatToRawIntBits(expected[i]), Float.floatToRawIntBits(actual[i]),
                    bySixteenth ? (bits >>> 19) & (SIXTEENTHS - 1) : -1);
        }
    }

    private void measureFloatEdges(Direction direction, double gradient, Mode mode,
                                   TranscendentalUlp.Declared declared) {
        final float[] edges = new float[POSITIVE_EDGES.length * 2];
        for (int i = 0; i < POSITIVE_EDGES.length; i++) {
            edges[2 * i] = POSITIVE_EDGES[i];
            edges[2 * i + 1] = -POSITIVE_EDGES[i];
        }
        final Tally tally = new Tally(DataType.FLOAT);
        runFloat(direction, edges, gradient, tally, false, "FLOAT/edges");
        report(direction, DataType.FLOAT, gradient, "edges", mode, declared, tally, false);
    }

    /**
     * All 65,536 patterns in one call, tallied per binade of x (HALF: sign and 5-bit exponent, 64 binades;
     * BFLOAT16: sign and 8-bit exponent, 512) into the report file, plus one whole-domain summary line.
     */
    private void measureSixteenBit(Direction direction, DataType dtype, double gradient, Mode mode,
                                   TranscendentalUlp.Declared declared) {
        final boolean half = dtype == DataType.HALF;
        final int mantissaBits = half ? 10 : 7;
        final double[] xs = new double[1 << 16];
        for (int pattern = 0; pattern < xs.length; pattern++) {
            xs[pattern] = half ? halfToFloat(pattern) : Float.intBitsToFloat(pattern << 16);
        }
        final INDArray x = array(xs, dtype);
        final INDArray g = direction == Direction.BACKWARD ? filled(xs.length, gradient, dtype) : null;
        final float[] expected = nativeRun(direction, x, g).castTo(DataType.FLOAT).dup('c').data().asFloat();
        final float[] actual =
                vendorRun(direction, x, g, dtype + "/all65536").castTo(DataType.FLOAT).dup('c').data().asFloat();
        final Tally[] binades = new Tally[1 << (16 - mantissaBits)];
        final Tally whole = new Tally(dtype);
        for (int pattern = 0; pattern < xs.length; pattern++) {
            final int binade = pattern >>> mantissaBits;
            if (binades[binade] == null) binades[binade] = new Tally(dtype);
            final int sixteenth = (pattern >>> (mantissaBits - 4)) & (SIXTEENTHS - 1);
            binades[binade].addSixteenBit(xs[pattern], expected[pattern], actual[pattern], sixteenth);
            whole.addSixteenBit(xs[pattern], expected[pattern], actual[pattern], -1);
        }
        for (int binade = 0; binade < binades.length; binade++) {
            report(direction, dtype, gradient, "binade" + binade + "(sign=" + (binade >>> (15 - mantissaBits))
                    + ",exponent=" + (binade & ((1 << (15 - mantissaBits)) - 1)) + ")", mode, declared,
                    binades[binade], true);
        }
        report(direction, dtype, gradient, "all65536", mode, declared, whole, false);
    }

    // ── the measurement ─────────────────────────────────────────────────────────────────────────

    private static final long[] HISTOGRAM_UPPER = {0, 1, 2, 3, 8, 16, Long.MAX_VALUE};
    private static final String[] HISTOGRAM_NAMES = {"0", "1", "2", "3", "4-8", "9-16", "17+"};

    /** One chunk's distances on the output dtype's lattice, with the specials kept apart. */
    private static final class Tally {
        final DataType dtype;
        long elements;
        long ulpPairs;
        final long[] histogram = new long[HISTOGRAM_UPPER.length];
        final long[] maxBySixteenth = new long[SIXTEENTHS];
        long maxNormal = -1;
        String maxNormalAt = "";
        long maxSubnormal = -1;
        String maxSubnormalAt = "";
        long nan;
        long nanPayload;
        long inf;
        long flush;
        long signedZero;
        final List<String> specialPairs = new ArrayList<>();

        Tally(DataType dtype) {
            this.dtype = dtype;
            Arrays.fill(maxBySixteenth, -1);
        }

        /** The special outcomes that are differences: a NaN's payload is not one (ADR-0154 Rule 1), so nanPayload
         *  is reported and itemised but not counted here. */
        long specials() {
            return nan + inf + flush + signedZero;
        }

        long maxUlp() {
            return Math.max(maxNormal, maxSubnormal);
        }

        /** FLOAT: the raw bits of the argument, native's result and the vendor's. */
        void addFloat(int x, int e, int a, int sixteenth) {
            elements++;
            final String at = String.format("x=0x%08x native=0x%08x vendor=0x%08x", x, e, a);
            if (special(Float.intBitsToFloat(e), Float.intBitsToFloat(a), e != a, at)) return;
            record(Math.abs(signedOrdinal(e) - signedOrdinal(a)), (e & 0x7F800000) == 0, sixteenth, at);
        }

        /** HALF / BFLOAT16: the argument and both results as the exact FLOAT values they hold. */
        void addSixteenBit(double x, float e, float a, int sixteenth) {
            elements++;
            final String at = String.format("x=%s native=%s vendor=%s", x, e, a);
            // NaN payloads do not survive the widening read, so only NaN-ness is compared here.
            final boolean bitsDiffer = !Float.isNaN(e) && Float.floatToRawIntBits(e) != Float.floatToRawIntBits(a);
            if (special(e, a, bitsDiffer, at)) return;
            final double smallestNormal = dtype == DataType.HALF ? 0x1.0p-14 : Float.MIN_NORMAL;
            record(TranscendentalUlp.ulpDistance(e, a, dtype), Math.abs(e) < smallestNormal, sixteenth, at);
        }

        /** True when the pair is a special outcome (counted here, never a distance). */
        private boolean special(float e, float a, boolean bitsDiffer, String at) {
            final boolean en = Float.isNaN(e);
            final boolean an = Float.isNaN(a);
            if (en || an) {
                if (en != an) {
                    nan++;
                    itemise("nan", at);
                } else if (bitsDiffer) {
                    nanPayload++;
                    itemise("nanPayload", at);
                }
                return true;
            }
            if (Float.isInfinite(e) || Float.isInfinite(a)) {
                if (e != a) {
                    inf++;
                    itemise("inf", at);
                }
                return true;
            }
            final boolean ez = e == 0.0f;
            final boolean az = a == 0.0f;
            if (ez || az) {
                if (ez != az) {
                    flush++;
                    itemise("flush", at);
                } else if (bitsDiffer) {
                    signedZero++;
                    itemise("signedZero", at);
                }
                return true;
            }
            return false;
        }

        private void itemise(String kind, String at) {
            if (specialPairs.size() < SPECIAL_PAIR_LIMIT) specialPairs.add(kind + " " + at);
        }

        private void record(long distance, boolean subnormal, int sixteenth, String at) {
            ulpPairs++;
            for (int bucket = 0; bucket < HISTOGRAM_UPPER.length; bucket++) {
                if (distance <= HISTOGRAM_UPPER[bucket]) {
                    histogram[bucket]++;
                    break;
                }
            }
            if (sixteenth >= 0 && distance > maxBySixteenth[sixteenth]) maxBySixteenth[sixteenth] = distance;
            if (subnormal) {
                if (distance > maxSubnormal) {
                    maxSubnormal = distance;
                    maxSubnormalAt = at;
                }
            } else if (distance > maxNormal) {
                maxNormal = distance;
                maxNormalAt = at;
            }
        }

        @Override
        public String toString() {
            final StringBuilder hist = new StringBuilder();
            for (int bucket = 0; bucket < histogram.length; bucket++) {
                if (bucket > 0) hist.append(',');
                hist.append(HISTOGRAM_NAMES[bucket]).append(':').append(histogram[bucket]);
            }
            final StringBuilder sixteenths = new StringBuilder();
            for (int i = 0; i < SIXTEENTHS; i++) {
                if (i > 0) sixteenths.append(',');
                sixteenths.append(maxBySixteenth[i] < 0 ? "-" : Long.toString(maxBySixteenth[i]));
            }
            return "elements=" + elements + " ulpPairs=" + ulpPairs
                    + " maxUlpNormal=" + Math.max(0, maxNormal) + " (" + maxNormalAt + ")"
                    + " maxUlpSubnormal=" + Math.max(0, maxSubnormal) + " (" + maxSubnormalAt + ")"
                    + " maxUlpBySixteenth=[" + sixteenths + "]"
                    + " histogram=" + hist
                    + " special{nan,nanPayload,inf,flush,signedZero}=" + nan + "," + nanPayload + "," + inf + ","
                    + flush + "," + signedZero;
        }
    }

    /** FLOAT bits as a signed lattice position: +0 and -0 both at the origin. */
    private static long signedOrdinal(int bits) {
        final long magnitude = bits & 0x7FFFFFFFL;
        return bits < 0 ? -magnitude : magnitude;
    }

    /**
     * One line per chunk: printed (unless {@code fileOnly}, the 16-bit per-binade lines) and appended to the report.
     * In FIXED_UP mode the shipped product is checked: no special outcome, and no finite pair beyond the declared
     * ONEDNN_ELTWISE tanh figure. RAW lines are the measurement itself and assert nothing beyond the helper running.
     */
    private static void report(Direction direction, DataType dtype, double gradient, String chunk, Mode mode,
                               TranscendentalUlp.Declared declared, Tally tally, boolean fileOnly) {
        final String line = REPORT_MARKER + " direction=" + direction + " dtype=" + dtype
                + (direction == Direction.BACKWARD ? " dLdz=" + gradient : "") + " chunk=" + chunk + " mode=" + mode
                + " evaluator=" + EVALUATOR + " declared=" + (declared == null ? "none" : declared.toString()) + " "
                + tally;
        if (!fileOnly) {
            System.out.println(line);
            for (String pair : tally.specialPairs) {
                System.out.println("SPECIAL_PAIR onednn_eltwise " + direction + "/" + dtype + "/" + chunk + " " + pair);
            }
        }
        appendReport(line);
        if (mode != Mode.FIXED_UP) return;
        final String where = direction + "/" + dtype + (direction == Direction.BACKWARD ? "/dLdz=" + gradient : "")
                + "/" + chunk;
        assertEquals(0L, tally.specials(), where + ": the fixed-up product must return native's special values "
                + "exactly; " + tally + " " + tally.specialPairs);
        if (declared != null) {
            assertTrue(!declared.inputDependent(), where + ": the ONEDNN_ELTWISE tanh figure is flat, got " + declared);
            assertTrue(tally.maxUlp() <= declared.at(0.0), where + ": a finite pair is farther from native than the "
                    + "declared figure " + declared + "; " + tally);
        }
    }

    /**
     * {@code -Donednn.tanh.report} when given; otherwise the batch's own log directory, the parent of the result store
     * run_test_batch.sh hands every test JVM ({@code -Ddl4j.test.results.dir=$WORKFLOW_LOG_DIR/test-results},
     * workflow_common.sh), so the RAW evidence stays with the batch's logs; outside a batch, {@code target/}.
     */
    static Path reportPath() {
        final String explicit = System.getProperty(REPORT_PROPERTY, "").trim();
        if (!explicit.isEmpty()) return Paths.get(explicit);
        final String results = System.getProperty(RESULTS_DIR_PROPERTY, "").trim();
        if (!results.isEmpty() && !results.startsWith("${")) {
            final Path batchLogDir = Paths.get(results).toAbsolutePath().getParent();
            if (batchLogDir != null) return batchLogDir.resolve(REPORT_FILE);
        }
        return Paths.get("target", REPORT_FILE);
    }

    private static void appendReport(String line) {
        final Path path = reportPath();
        try {
            final Path parent = path.toAbsolutePath().getParent();
            if (parent != null) Files.createDirectories(parent);
            Files.write(path, Collections.singletonList(line), StandardCharsets.UTF_8, StandardOpenOption.CREATE,
                    StandardOpenOption.APPEND);
        } catch (IOException e) {
            throw new UncheckedIOException("could not append the measurement to " + path, e);
        }
    }

    private static volatile String inventory;

    private static String inventoryReport() {
        String report = inventory;
        if (report == null) {
            report = TranscendentalUlp.inventoryReport();
            inventory = report;
        }
        return report;
    }

    /** The IEEE binary16 value of the 16 bits {@code half}. */
    private static float halfToFloat(int half) {
        final int exponent = (half >>> 10) & 0x1F;
        final int mantissa = half & 0x3FF;
        final float magnitude;
        if (exponent == 0) {
            magnitude = mantissa * 0x1.0p-24f;
        } else if (exponent == 31) {
            magnitude = mantissa == 0 ? Float.POSITIVE_INFINITY : Float.NaN;
        } else {
            magnitude = (1.0f + mantissa / 1024.0f) * (float) Math.scalb(1.0, exponent - 15);
        }
        return ((half >>> 15) & 1) == 1 ? -magnitude : magnitude;
    }
}
