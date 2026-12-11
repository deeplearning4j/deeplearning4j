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

import org.bytedeco.javacpp.DoublePointer;
import org.bytedeco.javacpp.IntPointer;
import org.eclipse.deeplearning4j.nd4j.backends.PjrtCpuOracle;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.iter.NdIndexIterator;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.api.ops.contract.KernelSpecContract;
import org.nd4j.linalg.api.ops.custom.BitCast;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.function.IntFunction;
import java.util.function.Supplier;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogConstruction.*;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.fail;

/**
 * ONE catalog-row output comparison policy, extracted from {@link KernelSpecLaneRowParityTest}
 * (moved, not copied -- that class now calls through here) so {@link
 * org.eclipse.deeplearning4j.nd4j.linalg.mixed.DelegationCatalogParityTest} can hold its
 * native-vs-vendor-helper outputs to the SAME policy instead of a plain {@code
 * assertEquals(INDArray, INDArray)}, which treats NaN != NaN and holds MATMUL/CONVOLUTION rows
 * (whose vendor GEMM/conv legitimately reassociates) to exact equality instead of the ADR-0141
 * contraction bound.
 *
 * <p>Dispatch ({@link #assertOutputMatches}): MATMUL rows go through {@link
 * #assertContractionBound}, a CONVOLUTION row whose own {@code convolution=} expansion is a real
 * contraction (every im2col+GEMM conv/deconv, plus the summation-based pooling kinds) goes through
 * {@link #assertConvolutionContractionBound}, a row whose own {@code fmaSum=} shape (KernelSpec.cpp's
 * CONTRACT_ROW inventory line) declares a product-fed sum AND whose lane registers {@code
 * NativeFmaPolicy::VENDOR_DECIDES} (FmaSumContraction.h -- the target's own code generator, not this
 * framework, decides contraction) goes through {@link #assertNotSignificantBound}, NumericsPermission.h's
 * declared-ULP bound (ADR-0141 "Bounded-numerics admission"), as does a row that depends on a
 * transcendental its lane evaluates with the target's own library ({@link TranscendentalUlp}, ADR-0179:
 * parity is bit-exact except for that declared bound), and every other row --
 * including a CONVOLUTION row with no contraction at all, such as {@code MAX_POOL}/{@code
 * MAX_POOL_BP} -- through {@link #assertRawBitExact}, which is NaN/Infinity-safe by construction
 * ({@code Double.doubleToLongBits}/{@code Float.floatToIntBits} canonicalize every NaN bit pattern
 * to the same value, so a NaN-vs-NaN element compares equal exactly when a plain {@code
 * assertEquals(INDArray, INDArray)} would not).
 *
 * <p>A contraction on a lane or a vendor helper ({@link #assertContractionBound}, {@link
 * #assertConvolutionContractionBound}, and the rows {@link #assertLaneMatchesNative} / {@link
 * #assertDelegationMatchesNative} are given) is bit-exact when the engine's contraction order and native's are both
 * FRAMEWORK, and otherwise held to {@link MatmulContractionBound}'s worst-case envelope at the call's own K ({@link
 * ContractionUlp}, {@code ContractionUlpBounds.h}, ADR-0184 decision 5). A fold row is decided the same way from the
 * fold orders ({@link FoldUlp}, {@code FoldUlpBounds.h}): bit-exact when both are FRAMEWORK, else the fold envelope
 * at the call's own length ({@link FoldMagnitude#envelopeBound}). An engine whose order the inventory does not state
 * FAILS naming the inventory line. A row with no engine under test (native against a reference evaluation) keeps the
 * envelope: that is the accuracy of the reference, not a lane-versus-native parity tolerance. The chained composites
 * (gradient rows, PEFT chains, swiglu, rms_norm_linear) keep their own derived envelope as the tolerance.
 */
public final class KernelCatalogComparison {
    private KernelCatalogComparison() {}

    private static final int REPORTED_MISMATCHES = 8;
    // At most this many special elements of one other-shape input are named on a mismatch line (elementInputs).
    private static final int REPORTED_SPECIAL_ELEMENTS = 8;

    // NumericsPermission.h's kNotSignificantUlpWide/kNotSignificantUlpNarrow (FLOAT32/DOUBLE
    // compute vs. HALF/BFLOAT16 output storage, post-round) are the declared bound of the one
    // contraction a target cannot keep unfused (a VENDOR_DECIDES lane's product-fed sum). They are
    // read from the catalog inventory's NOT_SIGNIFICANT_ULP line, never restated here.
    private static final Pattern NOT_SIGNIFICANT_ULP =
            Pattern.compile("^NOT_SIGNIFICANT_ULP WIDE (\\S+) NARROW (\\S+)$", Pattern.MULTILINE);

    /**
     * A {@link CatalogRow} for a DELEGATE-route eager vendor row ({@link
     * org.eclipse.deeplearning4j.nd4j.linalg.mixed.DelegationCatalogParityTest}, "this suite has
     * no lane concept" -- {@code lane} stays {@code null}, same as a plain {@link CatalogRow}
     * there today). {@code vendorEngine} is the vendor's own {@code DeviceProfile::engine} string
     * (e.g. {@code "oneDNN"}, {@code "acl"} -- the exact value {@code
     * DelegationCatalogParityTest}'s own {@code VendorEngine.device} already carries end to end,
     * never {@code ProgramApiMapping.api}, which is a finer per-region-family namespace such as
     * {@code "onednn.elementwise"} that several different mappings share one vendor under) --
     * the eager-delegation counterpart of {@link LaneUnderTest#coverageEngineName}, read by
     * {@link #isNotSignificantFmaCell}/{@link
     * #leafUlpBound} to key the native catalog report's {@code COVERAGE_DELEGATION_FMA_POLICY}/
     * {@code COVERAGE_DELEGATION_ULP} lines (KernelSpecConsistency.cpp) instead of returning the
     * strict bit-exact default unconditionally. Never adds a field to {@link CatalogRow} itself
     * (out of scope here); subclassing is the existing precedent ({@code
     * KernelSpecLaneRowParityTest}'s own {@code Case} already extends {@link CatalogRow} the same
     * way, per that class's own javadoc).
     */
    public static final class DelegationCatalogRow extends CatalogRow {
        public final String vendorEngine;

        public DelegationCatalogRow(String vendorEngine, DataType dtype, BuildRow build, List<ScalarRow> scalars,
                                     List<IArgRow> iArgs, List<LiteralIntRow> literalInts,
                                     IndexMovementRow indexMovement, List<AlignmentRow> alignments, MatmulRow matmul,
                                     SampleArgs sample) {
            super(null, dtype, build, scalars, iArgs, literalInts, indexMovement, alignments, matmul, sample);
            this.vendorEngine = vendorEngine;
        }
    }

    /**
     * Which side {@code expected} is, for failure text only -- it never changes a verdict. {@link
     * #NATIVE} for a native oracle. {@link #referenceLaneOracle} when {@code expected} is the
     * reference lane's output (KernelSpecLaneRowParityTest#oracleFor, ADR-0141 Phase 2). That label
     * prints as {@code oracle(reference)=}, and each reported element also carries native's own
     * helpers-off value for the same call, so a lane-vs-oracle mismatch also says where native stands.
     */
    public static final class ExpectedSide {
        public static final ExpectedSide NATIVE = new ExpectedSide("native", null);

        /**
         * {@code expected} is the artifact's OWN eager output in a JVM whose artifact carries no libnd4j CPU
         * kernels (the nd4j-tpu artifact: its eager path is the StableHLO/PJRT lane), so it is a lane-against-
         * itself consistency check and not native's value. Failure text only: the label says so instead of
         * printing "native".
         */
        public static final ExpectedSide ARTIFACT_EAGER = new ExpectedSide("artifact-eager (not native)", null);

        /**
         * {@code expected} is NativeDeclarableDtypeSweepTest's ladder reference -- the same call one dtype wider,
         * rounded down to the narrow run's output dtype -- and {@code actual} is native's OWN narrow run. Failure
         * text names them that way round, never "native" for the reference and "compiled" for native.
         */
        public static final ExpectedSide LADDER_REFERENCE = new ExpectedSide("wide-rounded-reference", "native", null);

        private final String label;
        /** What {@code actual} is, in failure text: "compiled" (a lane's output) for every side but the ladder's. */
        private final String actualLabel;
        private final INDArray nativeHelpersOff;

        private ExpectedSide(String label, INDArray nativeHelpersOff) {
            this(label, "compiled", nativeHelpersOff);
        }

        private ExpectedSide(String label, String actualLabel, INDArray nativeHelpersOff) {
            this.label = label;
            this.actualLabel = actualLabel;
            this.nativeHelpersOff = nativeHelpersOff;
        }

        /** {@code expected} is the reference lane's output; {@code nativeHelpersOff} is native's own
         *  helpers-off output for the same inputs. */
        public static ExpectedSide referenceLaneOracle(INDArray nativeHelpersOff) {
            return new ExpectedSide("oracle(reference)", nativeHelpersOff);
        }

        public String label() {
            return label;
        }

        public String actualLabel() {
            return actualLabel;
        }

        /** Per reported element: {@code " native=<value>"} where native's helpers-off value differs
         *  from {@code expected}, {@code " native=(same)"} where it agrees, and nothing for a native
         *  oracle. */
        IntFunction<String> nativeSuffix(INDArray expected) {
            if (nativeHelpersOff == null) return i -> "";
            if (nativeHelpersOff.length() != expected.length() || nativeHelpersOff.dataType() != expected.dataType()) {
                final String note = " native=<" + nativeHelpersOff.dataType() + Arrays.toString(nativeHelpersOff.shape())
                        + " vs oracle " + expected.dataType() + Arrays.toString(expected.shape()) + ">";
                return i -> note;
            }
            if (expected.dataType().isFPType()) {
                // Every float storage widens to DOUBLE exactly on a finite value, so a finite element compares its bits;
                // a NaN or infinity is the parity oracle's (specialValueParity), as in the comparison itself.
                final double[] n = nativeHelpersOff.castTo(DataType.DOUBLE).dup('c').data().asDouble();
                final double[] e = expected.castTo(DataType.DOUBLE).dup('c').data().asDouble();
                return i -> {
                    final ElementParity parity = specialValueParity(e[i], n[i]);
                    final boolean same = parity == ElementParity.FINITE
                            ? Double.doubleToRawLongBits(n[i]) == Double.doubleToRawLongBits(e[i])
                            : parity == ElementParity.AGREE;
                    return same ? " native=(same)" : " native=" + n[i];
                };
            }
            // Integral/BOOL storage: equal values are equal bits (assertRawBitExact's own integral rule).
            final long[] n = nativeHelpersOff.dup('c').data().asLong();
            final long[] e = expected.dup('c').data().asLong();
            return i -> n[i] == e[i] ? " native=(same)" : " native=" + n[i];
        }
    }

    /**
     * The one dispatch point every catalog-row comparison goes through: shape/dtype first, then
     * category-specific tolerance (MATMUL -> {@link #assertContractionBound}, a CONVOLUTION row
     * whose own expansion is a real contraction -> {@link #assertConvolutionContractionBound},
     * else the sum of {@link #fmaUlpBound} (a declared product-fed sum on a {@code
     * VENDOR_DECIDES} lane, {@link #isNotSignificantFmaCell}) and {@link #leafUlpBound} (a
     * declared-approximate transcendental leaf chain, {@link #composedTranscendentalUlpBound}) --
     * summed, never chosen between, since the two are independent sources of rounding on the SAME
     * cell (ADR-0141 "Bounded-numerics admission"'s own instruction to merge them into one bound) --
     * greater than zero -> {@link #assertNotSignificantBound} with that bound and, where that flat
     * bound rejects an element of a leaf chain, the per-element {@link #leafEnvelope} its
     * tolerances imply, else -> {@link #assertRawBitExact}).
     *
     * <p>A row that depends on a transcendental its lane evaluates with the target's own library
     * (ADR-0179; {@code TranscendentalUlpBounds.h}) has a third share, {@link #vendorRowBound}, read from
     * the same report. A row that IS that primitive ({@code LEAF}) is held to the declared ULP bound on the
     * output dtype's own lattice by {@link TranscendentalUlp#assertWithin}; a row with arithmetic around it
     * ({@code GLUE}) adds the share to the leaf share above. A row with no such line keeps its other rules
     * and is bit-exact when none applies: the declaration is the only place a transcendental's bound lives.
     *
     * @param outputIndex the row's own output index {@code expected}/{@code actual} were fetched
     *                    from -- {@link #assertConvolutionContractionBound} re-runs the row itself
     *                    to probe a magnitude bound and must read that SAME index back, not always
     *                    output 0 (a multi-output row's outputs do not all share one shape).
     */
    public static void assertOutputMatches(CatalogRow c, String context, INDArray[] inputs, INDArray expected,
                                             INDArray actual, int outputIndex) {
        assertOutputMatches(c, context, inputs, expected, ExpectedSide.NATIVE, actual, outputIndex);
    }

    /** {@link #assertOutputMatches(CatalogRow, String, INDArray[], INDArray, INDArray, int)}, with
     *  {@code side} naming what {@code expected} is in every failure message. */
    public static void assertOutputMatches(CatalogRow c, String context, INDArray[] inputs, INDArray expected,
                                             ExpectedSide side, INDArray actual, int outputIndex) {
        assertArrayEquals(expected.shape(), actual.shape(), context + ": shape");
        assertEquals(expected.dataType(), actual.dataType(), context + ": dtype");
        // An empty output (a zero-extent window's) holds no element: equal shape and dtype are the whole comparison.
        assertEquals(expected.isEmpty(), actual.isEmpty(), context + ": emptiness");
        if (expected.isEmpty()) return;

        if (expected.dataType().isFPType() && isCompositeEnvelopeRow(c.build.row)) {
            // A RowGraph row that contracts through nodes that are not linear (ReferenceLaneHarness.cpp's
            // rowUsesCompositeEnvelope): its re-run over |inputs| is no magnitude, so it is held to the radius its own
            // graph propagates, computed natively, never to the contraction bound below.
            assertWithinCompositeEnvelope(c, context, inputs, expected, side, actual, outputIndex);
            return;
        }
        if (expected.dataType().isFPType() && c.sample.linalgOp != null) {
            // A LINEAR_SOLVE row's floating result (its COVERAGE_BUILD_LINALG kind) rounds through eliminations,
            // substitutions, reflections or rotations: it is held to that kind's own error bound (LinalgErrorBound),
            // never to bit-exactness. A kind or output LinalgErrorBound states no bound for stays bit-exact below.
            final double u = MatmulContractionBound.unitRoundoff(expected.dataType());
            final double[] bounds = LinalgErrorBound.elementBounds(c.sample.linalgOp, outputIndex, inputs, expected, u,
                    c.sample.bArgs);
            if (bounds != null) {
                assertWithinLinalgBound(context, c.sample.linalgOp, outputIndex, bounds, expected, side, actual, u);
                return;
            }
        }
        if (isContractionCategory(c.build.category, c.build.row)) {
            if ("MATMUL".equals(c.build.category)) {
                assertContractionBound(c, context, inputs, expected, actual, outputIndex, side);
            } else if (!expected.dataType().isFPType()) {
                // An im2col/GEMM convolution whose result is an integer has no rounding to bound:
                // integer products and sums are exact modulo the storage width in every summation
                // order, so native and a lane agree bit for bit or one of them is wrong.
                assertRawBitExact(context, expected, actual, side.label(), side.actualLabel(), side.nativeSuffix(expected));
            } else {
                assertConvolutionContractionBound(c, context, inputs, expected, actual, outputIndex, side);
            }
        } else {
            final String report = catalogInventory();
            // A FOLD row is decided from the fold orders (FoldUlpBounds.h FoldOrder, ADR-0184 decision 5): bit-exact
            // when the engine's and native's are both FRAMEWORK, else the fold envelope at the row's own length. An
            // eager vendor folds in the library's own order (VENDOR). A delegation lane's order is its own
            // ENGINE_FOLD_ORDER: VENDOR when its emitted REDUCE is a library primitive declared not native-ordered
            // (onednn_graph, acl, nnapi: LibraryReduceSemantics::nativeFoldOrder false), whose floating SUM / PROD
            // reduceMonoidLegality admits with the REASSOCIATED property -- fold order is a tolerance this comparison
            // applies, never a decline (ReduceContract.cpp). A lane whose REDUCE expands, or whose library folds in
            // native's order, is FRAMEWORK and keeps the bit-exact rule below.
            if (c instanceof DelegationCatalogRow || c.lane != null) {
                final FoldUlp.Family family = FoldUlp.familyOfRow(c.build.row, report);
                if (family != null && ContractionUlp.hasDeclaredDtype(expected.dataType())) {
                    final String engine = c instanceof DelegationCatalogRow
                            ? helperEngineOf(((DelegationCatalogRow) c).vendorEngine, context)
                            : c.lane.coverageEngineName;
                    if (!FoldUlp.oweBits(engine, family, expected.dataType(), report)) {
                        assertFoldEnvelope(c, engine, family, context, inputs, expected, side, actual, outputIndex);
                        return;
                    }
                }
            }
            final double fmaUlp = fmaUlpBound(c, expected.dataType(), report);
            final double composedUlp = leafUlpBound(c, report);
            final TranscendentalUlp.RowBound vendor = vendorRowBound(c, expected.dataType(), report);
            // A vendor-evaluated transcendental's declared share joins the leaf share: the flat bound and the
            // leaf envelope (whose leaves the native walk reads from the same declaration) stay one bound.
            final double leafUlp = composedUlp + (vendor == null ? 0.0 : vendor.ulp);
            final IntFunction<String> inputsAt = elementInputs(inputs, expected);
            final IntFunction<String> nativeAt = side.nativeSuffix(expected);
            final IntFunction<String> operands = i -> nativeAt.apply(i) + inputsAt.apply(i);
            if (vendor != null && vendor.leafShaped && fmaUlp + composedUlp == 0.0) {
                // The row is the vendor primitive itself (the report's LEAF shape): its result is held to the
                // declared bound on the output dtype's own ULP lattice, with no unit-scale floor to widen it.
                TranscendentalUlp.assertWithin(context + " [" + side.label() + " vs " + c.lane.coverageEngineName
                        + " vendor-evaluated transcendental]", expected, actual, vendor.ulp, operands);
            } else if (fmaUlp + leafUlp > 0.0) {
                final String flatFailure = notSignificantFailure(context, expected, actual, fmaUlp + leafUlp, fmaUlp,
                        null, side.label(), operands);
                if (flatFailure != null) {
                    // Only a result the flat bound rejects asks for the leaf envelope: it admits more, never less.
                    final double[] leafAllowance =
                            leafUlp > 0.0 ? leafEnvelope(c, inputs, expected, outputIndex) : null;
                    if (leafAllowance == null) fail(flatFailure);
                    final String envelopeFailure = notSignificantFailure(context, expected, actual, fmaUlp + leafUlp,
                            fmaUlp, leafAllowance, side.label(), operands);
                    printLeafEnvelopeAudit(c, context, expected, actual, fmaUlp + leafUlp, fmaUlp, leafAllowance,
                            outputIndex);
                    if (envelopeFailure != null) fail(envelopeFailure);
                }
            } else {
                assertRawBitExact(context, expected, actual, side.label(), side.actualLabel(), operands);
            }
        }
    }

    /**
     * Each reported element's operands: for every numeric input with the output's own shape,
     * {@code " inputs=[in<k>=<value>, ...]"} at that element; and for every floating input of another
     * shape (a recurrent weight, an initial state, a bias: it has no element at the output's index),
     * {@code " specials=[in<k>@[coordinates]=<value>, ...]"}, the positions of its special elements
     * ({@link #specialElements}). A mismatch line then names the values that produced it; the special
     * classes (NaN, infinities, signed zeros, subnormals) a lane gets wrong are decided by them. Empty
     * when no input shares the output's shape and no other-shape input holds a special element.
     */
    private static IntFunction<String> elementInputs(INDArray[] inputs, INDArray expected) {
        final List<double[]> values = new ArrayList<>();
        final List<Integer> ordinals = new ArrayList<>();
        final StringBuilder specials = new StringBuilder();
        if (inputs != null) {
            for (int k = 0; k < inputs.length; k++) {
                final INDArray in = inputs[k];
                // An empty input (a zero-extent dL/dz) has no element at any index and no special element.
                if (in == null || in.isEmpty() || !in.dataType().isNumerical()) continue;
                if (Arrays.equals(in.shape(), expected.shape())) {
                    values.add(in.castTo(DataType.DOUBLE).dup('c').data().asDouble());
                    ordinals.add(k);
                } else if (in.dataType().isFPType()) {
                    final String named = specialElements(k, in);
                    if (!named.isEmpty()) specials.append(specials.length() == 0 ? "" : ", ").append(named);
                }
            }
        }
        final String specialSuffix = specials.length() == 0 ? "" : " specials=[" + specials + "]";
        if (values.isEmpty()) return i -> specialSuffix;
        return i -> {
            final StringBuilder s = new StringBuilder(" inputs=[");
            for (int v = 0; v < values.size(); v++) {
                if (v > 0) s.append(", ");
                s.append("in").append(ordinals.get(v)).append('=').append(values.get(v)[i]);
            }
            return s.append(']').append(specialSuffix).toString();
        };
    }

    /**
     * The special elements of floating input {@code in} (ordinal {@code ordinal}): NaN, +-Infinity, -0, and a
     * subnormal of the input's own storage type ({@link TranscendentalUlp#minNormal}), each as {@code in<k>@[coordinates]=<value>}
     * with C-order coordinates, at most {@link #REPORTED_SPECIAL_ELEMENTS} of them and then the count of the rest.
     */
    private static String specialElements(int ordinal, INDArray in) {
        final double[] v = in.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        final long[] shape = in.shape();
        final double minNormal = TranscendentalUlp.minNormal(in.dataType());
        final StringBuilder s = new StringBuilder();
        int named = 0;
        int rest = 0;
        for (int i = 0; i < v.length; i++) {
            final double x = v[i];
            final boolean special = Double.isNaN(x) || Double.isInfinite(x)
                    || Double.doubleToRawLongBits(x) == Long.MIN_VALUE || (x != 0.0 && Math.abs(x) < minNormal);
            if (!special) continue;
            if (named == REPORTED_SPECIAL_ELEMENTS) {
                rest++;
                continue;
            }
            if (named > 0) s.append(", ");
            s.append("in").append(ordinal).append('@').append(Arrays.toString(coordinatesOf(i, shape))).append('=')
                    .append(x);
            named++;
        }
        if (rest > 0) s.append(", in").append(ordinal).append(" +").append(rest).append(" more");
        return s.toString();
    }

    /** The C-order coordinates of flat element {@code flat} of an array of {@code shape}. */
    private static long[] coordinatesOf(long flat, long[] shape) {
        final long[] at = new long[shape.length];
        for (int d = shape.length - 1; d >= 0; d--) {
            if (shape[d] == 0) continue;
            at[d] = flat % shape[d];
            flat /= shape[d];
        }
        return at;
    }

    /**
     * True when {@code category}/{@code row} (a row's own {@code BuildRow.category}/{@code .row})
     * routes through {@link #assertOutputMatches}'s contraction-tolerant bound instead of exact
     * comparison. One reading of the C++ predicate (ReferenceLaneHarness.cpp's
     * {@code rowIsVendorOrderedContraction}): the spec inventory's CONTRACT_ROW line prints it as
     * {@code vendorOrderedContraction=} (the category test plus a walk of the composite and every
     * compositeAlternatives entry for a node naming a MATMUL, or GEMM-expansion CONVOLUTION, row), and
     * that field is authoritative when this build's report carries it. An older report without the
     * field falls back to the category rule below -- the predicate's category half -- so a report
     * from before the field existed never widens the bound set. {@link #assertOutputMatches}'s own
     * dispatch and any caller holding only a {@code category}/{@code row} pair, not yet a full
     * {@code CatalogRow} (e.g. {@link KernelPrimitiveValueTest}'s value comparison), key off this
     * SAME decision, so a future category never needs updating in two places.
     */
    public static boolean isContractionCategory(String category, String row) {
        final String contractLine = cachedContractInventoryRow(row);
        if (contractLine != null) {
            Matcher printed = Pattern.compile("(?:^| )vendorOrderedContraction=(\\S+)").matcher(contractLine);
            if (printed.find()) return "1".equals(printed.group(1));
        }
        if ("MATMUL".equals(category)) return true;
        return "CONVOLUTION".equals(category) && isConvolutionContraction(row);
    }

    /**
     * True when {@code row}'s CONTRACT_ROW line prints {@code compositeEnvelope=1}: a RowGraph row that contracts
     * (a MATMUL node) through a node outside the one linear-node set (ReferenceLaneHarness.cpp's
     * {@code rowUsesCompositeEnvelope}). Such a row is held to {@link #assertWithinCompositeEnvelope}, never to the
     * |inputs| contraction bound, whose re-run is no magnitude for it. A report with no line for the row, or no
     * field, states none.
     */
    static boolean isCompositeEnvelopeRow(String row) {
        final String contractLine = cachedContractInventoryRow(row);
        if (contractLine == null) return false;
        Matcher printed = Pattern.compile("(?:^| )compositeEnvelope=(\\S+)").matcher(contractLine);
        return printed.find() && "1".equals(printed.group(1));
    }

    /**
     * The composite error envelope verdict of output {@code outputIndex}: bit-exact, or every differing element
     * within the radius native propagates through the row's own RowGraph ({@code
     * NativeOps#evaluateOpLeafEnvelopeOnReferenceLane} answers a compositeEnvelope row with it), centred on native's
     * walk of the graph, which must be {@code expected}'s own value. Any non-empty verdict is a failure: the
     * envelope never declines, and a node it cannot bound (no rule, a guard that fails, a non-finite radius) is named
     * in the verdict, never a reason to fall back to another bound. The lane under test names the transcendental
     * evaluator whose declared vendor share joins the radius; a {@link DelegationCatalogRow} reads EXACT, as the
     * native vendor verdict does.
     */
    private static double[] extractDoublesCOrder(INDArray array) {
        final long length = array.length();
        final double[] out = new double[(int) length];
        if (length == 0) return out;
        if (array.rank() == 0) {
            out[0] = array.getDouble(0);
            return out;
        }
        NdIndexIterator iter = new NdIndexIterator('c', array.shape());
        int idx = 0;
        while (iter.hasNext()) {
            out[idx++] = array.getDouble(iter.next());
        }
        return out;
    }

    private static void assertWithinCompositeEnvelope(CatalogRow c, String context, INDArray[] inputs,
                                                      INDArray expected, ExpectedSide side, INDArray actual,
                                                      int outputIndex) {
        final double[] oracle = extractDoublesCOrder(expected);
        final double[] lane = extractDoublesCOrder(actual);
        boolean identical = true;
        for (int i = 0; i < oracle.length && identical; i++) identical = Double.compare(lane[i], oracle[i]) == 0;
        if (identical) return;
        final long length = expected.length();
        // A delegated helper, or a row compared with no lane under test, reads the EXACT evaluator.
        final String laneEngine = c instanceof DelegationCatalogRow || c.lane == null ? null : c.lane.coverageEngineName;
        DynamicCustomOp op = buildEagerOp(c, inputs);
        // OpContext#close() declares `throws Exception`; close explicitly in a finally, as leafEnvelope does.
        OpContext opContext = KernelCatalogConstruction.eagerContextWithOutputs(op);
        try {
            try (DoublePointer radius = new DoublePointer(length)) {
                final String verdict = Nd4j.getNativeOps().evaluateOpLeafEnvelopeOnReferenceLane(
                        null, op.opHash(), opContext.contextPointer(), laneEngine, outputIndex, radius, length);
                if (!verdict.isEmpty()) {
                    fail(context + ": the composite error envelope failed (" + verdict + "): a node it cannot "
                            + "bound or a reference-lane defect, never a reason to fall back to another bound.");
                }
                final double[] centre = extractDoublesCOrder(opContext.getOutputArrays().get(outputIndex));
                final IntFunction<String> nativeAt = side.nativeSuffix(expected);
                final StringBuilder report = new StringBuilder();
                final double[] bound = new double[oracle.length];
                int mismatches = 0;
                int caseThree = 0;
                int worst = -1;
                double worstRatio = 0.0;
                for (int i = 0; i < oracle.length; i++) {
                    final double encoded = radius.get(i);
                    final boolean caseThreeElement = isCaseThreeRadius(encoded);
                    bound[i] = Math.abs(encoded);
                    if (caseThreeElement) caseThree++;
                    if (Double.compare(centre[i], oracle[i]) != 0) {
                        fail(context + ": element " + i + ": the composite graph's native walk gives " + centre[i]
                                + ", " + side.label() + " holds " + oracle[i]
                                + " (the graph is not native's program)");
                    }
                    if (Double.compare(lane[i], oracle[i]) == 0) continue;
                    // ADR-0141 case (3): a non-finite reading on either side is legitimate; a finite one is held to
                    // the bound.
                    if (caseThreeElement && (!Double.isFinite(lane[i]) || !Double.isFinite(oracle[i]))) continue;
                    final double distance = Math.abs(lane[i] - oracle[i]);
                    final double allowed = bound[i];
                    final double ratio = allowed > 0.0 ? distance / allowed : Double.POSITIVE_INFINITY;
                    if (worst < 0 || !(ratio <= worstRatio)) {
                        worst = i;
                        worstRatio = ratio;
                    }
                    if (distance <= allowed) continue;
                    if (mismatches++ < 8) {
                        report.append("\n  [").append(i).append("] ").append(side.label()).append('=')
                                .append(oracle[i]).append(" actual=").append(lane[i]).append(" |d|=")
                                .append(distance).append(" radius=").append(allowed).append(nativeAt.apply(i));
                    }
                }
                printCompositeEnvelopeAudit(c, context, inputs, expected, oracle, lane, bound, outputIndex,
                        laneEngine, worst, mismatches, caseThree);
                if (oracle.length > 0 && caseThree == oracle.length) {
                    fail(context + " [" + side.label() + " vs " + (laneEngine == null ? "delegate" : laneEngine)
                            + " composite error envelope]: every one of the " + oracle.length
                            + " elements is an ADR-0141 case-(3) element, which bounds no reading: no evidence");
                }
                if (mismatches > 0) {
                    fail(context + " [" + side.label() + " vs " + (laneEngine == null ? "delegate" : laneEngine)
                            + " composite error envelope]: " + mismatches + "/" + oracle.length
                            + " elements outside the radius:" + report);
                }
            }
        } finally {
            try {
                opContext.close();
            } catch (Exception e) {
                throw new RuntimeException(c + ": failed to close the composite-envelope OpContext", e);
            }
        }
    }

    /**
     * The acceptance audit of a cell the flat bound rejected and the leaf envelope then judged (coordinator ruling
     * 08b7a19a, the loss-reduction rows): one {@code LEAF_ENVELOPE_CELL} line naming the element with the largest
     * |d| / bound, how many elements the flat bound and the envelope each leave outside, and every element the flat
     * bound rejected with its |d|, its envelope and its flat bound. The bounds are {@link #notSignificantFailure}'s
     * own, recomputed here only for this line; it decides nothing.
     */
    private static void printLeafEnvelopeAudit(CatalogRow c, String context, INDArray expected, INDArray actual,
                                               double declaredUlpBound, double fmaUlpBound, double[] leafAllowance,
                                               int outputIndex) {
        final DataType dtype = expected.dataType();
        final double minNormal = minNormalMagnitude(dtype);
        final double[] e = expected.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        final double[] a = actual.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        if (leafAllowance.length != e.length) return;
        int flatOutside = 0;
        int outside = 0;
        int worst = -1;
        double worstRatio = 0.0;
        final StringBuilder rejected = new StringBuilder();
        for (int i = 0; i < e.length; i++) {
            // The special-value classes are held exactly, before either bound is consulted.
            if (!Double.isFinite(e[i]) || !Double.isFinite(a[i]) || e[i] == 0.0 || a[i] == 0.0
                    || Math.abs(e[i]) < minNormal || Double.compare(e[i], a[i]) == 0) {
                continue;
            }
            final double flat = notSignificantBound(dtype, e[i], fmaUlpBound, declaredUlpBound - fmaUlpBound);
            final double envelope = notSignificantBound(dtype, e[i], fmaUlpBound, 0.0) + leafAllowance[i];
            final double bound = Math.max(flat, envelope);
            final double distance = Math.abs(e[i] - a[i]);
            if (distance > bound) outside++;
            if (distance > flat && flatOutside++ < REPORTED_MISMATCHES) {
                rejected.append(" [").append(i).append("]|d|=").append(distance).append(",envelope=")
                        .append(envelope).append(",flat=").append(flat);
            }
            final double ratio = distance / bound;
            if (worst < 0 || ratio > worstRatio) {
                worst = i;
                worstRatio = ratio;
            }
        }
        final String engine = c instanceof DelegationCatalogRow ? "delegate" : c.lane.coverageEngineName;
        System.out.println("LEAF_ENVELOPE_CELL row=" + c.build.row + " engine=" + engine + " dtype=" + dtype
                + " output=" + outputIndex + " elements=" + e.length + " flatOutside=" + flatOutside + " outside="
                + outside + (worst < 0 ? " worst=none" : " worst=" + worst + " ratio=" + worstRatio)
                + " flatRejected=" + rejected + " context=" + context);
    }

    /**
     * The acceptance audit of a row moved from the |inputs| contraction bound to the composite error envelope
     * (coordinator ruling 254294ea): one {@code COMPOSITE_ENVELOPE_CELL} line per compared cell that is not
     * bit-identical. It names the element with the largest |d| / radius, with its |d|, its radius and the old bound
     * there. It also says whether the old bound admitted every element, gives the largest radius / old-bound ratio
     * over elements with a positive old bound, and counts the non-positive ones. The old bound is computed only for
     * this line and decides nothing.
     */
    private static void printCompositeEnvelopeAudit(CatalogRow c, String context, INDArray[] inputs, INDArray expected,
                                                    double[] oracle, double[] lane, double[] radius,
                                                    int outputIndex, String laneEngine, int worst, int mismatches,
                                                    int caseThree) {
        String old;
        try {
            final double[] oldBound = oldContractionBound(c, inputs, expected, outputIndex);
            boolean oldAdmits = true;
            double maxRadiusOverOld = 0.0;
            int nonPositive = 0;
            for (int i = 0; i < oracle.length; i++) {
                final double distance = Math.abs(lane[i] - oracle[i]);
                if (Double.compare(lane[i], oracle[i]) != 0 && !(distance <= oldBound[i])) oldAdmits = false;
                if (oldBound[i] > 0.0) {
                    maxRadiusOverOld = Math.max(maxRadiusOverOld, radius[i] / oldBound[i]);
                } else {
                    nonPositive++;
                }
            }
            old = " oldBoundAtWorst=" + (worst >= 0 ? oldBound[worst] : Double.NaN) + " oldAdmits=" + oldAdmits
                    + " maxRadiusOverOld=" + maxRadiusOverOld + " oldNonPositive=" + nonPositive;
        } catch (Throwable unavailable) {
            old = " oldBound=unavailable(" + unavailable.getMessage() + ")";
        }
        final String worstText = worst < 0 ? " worst=none"
                : " worst=" + worst + " maxErr=" + Math.abs(lane[worst] - oracle[worst]) + " radius="
                        + radius[worst] + " ratio=" + Math.abs(lane[worst] - oracle[worst]) / radius[worst];
        System.out.println("COMPOSITE_ENVELOPE_CELL row=" + c.build.row + " engine="
                + (laneEngine == null ? "delegate" : laneEngine) + " dtype=" + expected.dataType() + " output="
                + outputIndex + " elements=" + oracle.length + " outside=" + mismatches + " caseThree=" + caseThree
                + worstText + old + " context=" + context);
    }

    /**
     * Whether a composite-envelope radius marks an ADR-0141 case-(3) element: the native side's sign-bit mark
     * (ReferenceLaneHarness.cpp's envelopeMarkCaseThree, set where envelopeFiniteTermsOverflow -- this side's
     * {@link MatmulContractionBound.Tolerance#overflowMask} test -- holds, and wherever such an element reaches). Its
     * magnitude bounds a finite reading only; a non-finite reading on either side is legitimate there.
     */
    static boolean isCaseThreeRadius(double encoded) {
        return (Double.doubleToRawLongBits(encoded) & Long.MIN_VALUE) != 0L;
    }

    /** The native precision envelope's decline prefix (ReferenceLaneHarness.cpp's kPrecisionEnvelopeDeclines). */
    static final String PRECISION_ENVELOPE_DECLINES = "PRECISION_ENVELOPE_DECLINES:";

    /**
     * One output's ladder precision envelope ({@code NativeOps#evaluateOpPrecisionEnvelopeOnReferenceLane}, ADR-0203
     * section 9): per element in C order a centre and a radius holding both the exact value of the row's program and
     * native's own reading of it, the radius's sign bit marking an ADR-0141 case-(3) element; or the native decline.
     */
    static final class PrecisionEnvelope {
        final double[] centre;
        final double[] radius;
        /** The centre is native's RowGraph walk, so the radius bounds a faithful evaluation's distance from it;
         *  false for the body walk, whose radius bounds |native - exact| directly. */
        final boolean centreIsNativeWalk;
        final String declined;

        private PrecisionEnvelope(double[] centre, double[] radius, boolean centreIsNativeWalk, String declined) {
            this.centre = centre;
            this.radius = radius;
            this.centreIsNativeWalk = centreIsNativeWalk;
            this.declined = declined;
        }
    }

    /** The precision envelope of output {@code outputIndex} of {@code op}, bound as an eager call binds it. A verdict
     *  that is neither empty nor a decline (CONTRACT_VIOLATION, REJECTED, REFERENCE_ERROR) is a failure. */
    static PrecisionEnvelope precisionEnvelope(CatalogRow c, DynamicCustomOp op, int outputIndex) {
        // OpContext#close() declares `throws Exception`; close explicitly in a finally, as the composite envelope does.
        OpContext opContext = KernelCatalogConstruction.eagerContextWithOutputs(op);
        try {
            final long length = opContext.getOutputArrays().get(outputIndex).length();
            try (DoublePointer centre = new DoublePointer(length); DoublePointer radius = new DoublePointer(length);
                 IntPointer centreKind = new IntPointer(1L)) {
                centreKind.put(0L, 0);
                final String verdict = Nd4j.getNativeOps().evaluateOpPrecisionEnvelopeOnReferenceLane(null,
                        op.opHash(), opContext.contextPointer(), outputIndex, centre, radius, centreKind, length);
                if (verdict.startsWith(PRECISION_ENVELOPE_DECLINES)) {
                    return new PrecisionEnvelope(null, null, false, verdict);
                }
                if (!verdict.isEmpty()) {
                    fail(c + ": the ladder precision envelope of output " + outputIndex + " failed (" + verdict + ")");
                }
                final double[] centreValues = new double[(int) length];
                final double[] radiusValues = new double[(int) length];
                centre.get(centreValues);
                radius.get(radiusValues);
                return new PrecisionEnvelope(centreValues, radiusValues, centreKind.get(0L) != 0, null);
            }
        } finally {
            try {
                opContext.close();
            } catch (Exception e) {
                throw new RuntimeException(c + ": failed to close the precision-envelope OpContext", e);
            }
        }
    }

    /** Whether {@code a} and {@code b} hold the same value bits at every element (a NaN of any payload alike). */
    static boolean identicalElements(INDArray a, INDArray b) {
        if (a.length() != b.length()) return false;
        final double[] x = a.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        final double[] y = b.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        for (int i = 0; i < x.length; i++) {
            if (Double.compare(x[i], y[i]) != 0) return false;
        }
        return true;
    }

    /**
     * The ladder's precision-envelope verdict (ADR-0203 section 9; rulings b6cd3ee7, af3fc72d), the
     * {@link ExpectedSide#LADDER_REFERENCE} side only: native's narrow run {@code narrow} against the wide run
     * {@code wide} rounded down to {@code wideRounded}, judged by the two calls' own precision envelopes. Returns
     * {@code null} when every element is accepted, the native decline when either call's envelope declines (the
     * caller then keeps its own comparison, the decline named), and fails otherwise.
     */
    static String assertLadderWithinPrecisionEnvelope(CatalogRow c, String context, DynamicCustomOp narrowOp,
                                                      INDArray narrow, DynamicCustomOp wideOp, INDArray wide,
                                                      INDArray wideRounded, int outputIndex) {
        return assertLadderWithinPrecisionEnvelope(c, context, narrowOp, narrow, wideOp, wide, wideRounded,
                outputIndex, false);
    }

    static String assertLadderWithinPrecisionEnvelope(CatalogRow c, String context, DynamicCustomOp narrowOp,
                                                      INDArray narrow, DynamicCustomOp wideOp, INDArray wide,
                                                      INDArray wideRounded, int outputIndex,
                                                      boolean finiteArithmeticProven) {
        assertArrayEquals(wideRounded.shape(), narrow.shape(), context + ": shape");
        assertEquals(wideRounded.dataType(), narrow.dataType(), context + ": dtype");
        assertEquals(wideRounded.length(), wide.length(), context + ": the wide run's element count");
        final PrecisionEnvelope narrowEnvelope = precisionEnvelope(c, narrowOp, outputIndex);
        if (narrowEnvelope.declined != null) return "the narrow call: " + narrowEnvelope.declined;
        final PrecisionEnvelope wideEnvelope = precisionEnvelope(c, wideOp, outputIndex);
        if (wideEnvelope.declined != null) return "the wide call: " + wideEnvelope.declined;
        final String failure = ladderPrecisionFailure(narrow.dataType(),
                narrow.castTo(DataType.DOUBLE).dup('c').data().asDouble(),
                wideRounded.castTo(DataType.DOUBLE).dup('c').data().asDouble(),
                wide.castTo(DataType.DOUBLE).dup('c').data().asDouble(),
                narrowEnvelope.centre, narrowEnvelope.radius, narrowEnvelope.centreIsNativeWalk,
                wideEnvelope.centre, wideEnvelope.radius, wideEnvelope.centreIsNativeWalk,
                finiteArithmeticProven);
        if (failure != null) {
            fail(context + " [" + ExpectedSide.LADDER_REFERENCE.label() + " vs "
                    + ExpectedSide.LADDER_REFERENCE.actualLabel() + ", ladder precision envelope]: " + failure);
        }
        return null;
    }

    /**
     * The ladder precision envelope's comparison, element by element; {@code null} when every element is accepted,
     * else why not. {@code centreN}/{@code radiusN} are the narrow call's envelope and {@code centreW}/{@code radiusW}
     * the wide call's: each holds the exact value of the row's program and that call's native reading.
     * <ul>
     *   <li>The program is native's: each run lies within its own call's envelope, never compared bit for bit
     *       with a centre the envelope evaluated in DOUBLE (ruling af3fc72d check 1).</li>
     *   <li>Check 2 (ruling 9a13c901): {@code |narrow - wideRounded| <= radiusN + radiusW} plus the round-down's half
     *       ULP of {@code type} at {@code wideRounded}. A body-walk radius bounds {@code |native - exact|} directly.
     *       A RowGraph envelope ({@code walkN}/{@code walkW}) is centred on native's walk and bounds a faithful
     *       evaluation's distance from it, so there {@code |native - exact| <= |native - centre| + radius}: the
     *       centre distance joins, and it is 0 whenever native's bits are its walk's. A reading beyond that is a
     *       defect.</li>
     *   <li>An ADR-0141 case-(3) element (a radius's sign bit) admits a non-finite reading on either side; every other
     *       non-finite pair must agree in value class. An output whose every element is case (3) carries no evidence.</li>
     * </ul>
     */
    static String ladderPrecisionFailure(DataType type, double[] narrow, double[] wideRounded, double[] wide,
                                         double[] centreN, double[] radiusN, boolean walkN,
                                         double[] centreW, double[] radiusW, boolean walkW) {
        return ladderPrecisionFailure(type, narrow, wideRounded, wide, centreN, radiusN, walkN, centreW, radiusW,
                walkW, false);
    }

    static String ladderPrecisionFailure(DataType type, double[] narrow, double[] wideRounded, double[] wide,
                                         double[] centreN, double[] radiusN, boolean walkN,
                                         double[] centreW, double[] radiusW, boolean walkW,
                                         boolean finiteArithmeticProven) {
        final int n = narrow.length;
        if (wideRounded.length != n || wide.length != n || centreN.length != n || radiusN.length != n
                || centreW.length != n || radiusW.length != n) {
            return "the runs and their envelopes hold different element counts";
        }
        final StringBuilder report = new StringBuilder();
        int outside = 0;
        int caseThree = 0;
        for (int i = 0; i < n; i++) {
            final boolean caseThreeN = isCaseThreeRadius(radiusN[i]);
            final boolean caseThreeW = isCaseThreeRadius(radiusW[i]);
            if (caseThreeN || caseThreeW) caseThree++;
            if (Double.compare(narrow[i], wideRounded[i]) == 0) continue;
            final double rn = Math.abs(radiusN[i]);
            final double rw = Math.abs(radiusW[i]);
            final String narrowSide = outsideOwnEnvelope(narrow[i], centreN[i], rn, caseThreeN);
            if (narrowSide != null) {
                return "element " + i + ": native's narrow run " + narrowSide + " -- the envelope's program is not "
                        + "native's";
            }
            final String wideSide = outsideOwnEnvelope(wide[i], centreW[i], rw, caseThreeW);
            if (wideSide != null) {
                return "element " + i + ": native's wide run " + wideSide + " -- the envelope's program is not "
                        + "native's";
            }
            if (!Double.isFinite(narrow[i]) || !Double.isFinite(wideRounded[i]) || !Double.isFinite(centreN[i])
                    || !Double.isFinite(centreW[i])) {
                if (caseThreeN || caseThreeW) continue;
                if (outside++ < REPORTED_MISMATCHES) {
                    report.append("\n  [").append(i).append("] native=").append(narrow[i])
                            .append(" wide-rounded=").append(wideRounded[i])
                            .append(" differ in value class outside an ADR-0141 case-(3) element");
                }
                continue;
            }
            final double dn = walkN ? Math.abs(narrow[i] - centreN[i]) : 0.0;
            final double dw = walkW ? Math.abs(wide[i] - centreW[i]) : 0.0;
            final double allowed = rn + rw + dn + dw + 0.5 * TranscendentalUlp.spacing(wideRounded[i], type);
            final double distance = Math.abs(narrow[i] - wideRounded[i]);
            if (distance <= allowed) continue;
            if (outside++ < REPORTED_MISMATCHES) {
                report.append("\n  [").append(i).append("] native=").append(narrow[i]).append(" wide-rounded=")
                        .append(wideRounded[i]).append(" |d|=").append(distance).append(" allowed=").append(allowed)
                        .append(" (narrow centre ").append(centreN[i]).append(" radius ").append(rn)
                        .append(", wide centre ").append(centreW[i]).append(" radius ").append(rw).append(')');
            }
        }
        if (n > 0 && caseThree == n && !finiteArithmeticProven) {
            return "every one of the " + n + " elements is an ADR-0141 case-(3) element, which bounds no reading: "
                    + "no evidence";
        }
        if (outside > 0) return outside + "/" + n + " elements outside the ladder precision envelope:" + report;
        return null;
    }

    /** {@code null} when {@code value} lies within {@code radius} of {@code centre} (a finite pair), agrees with it in
     *  value class (a non-finite one), or is any reading of a case-(3) element whose finite reading the radius bounds;
     *  else what it holds. */
    private static String outsideOwnEnvelope(double value, double centre, double radius, boolean caseThree) {
        if (Double.isFinite(value) && Double.isFinite(centre)) {
            final double d = Math.abs(value - centre);
            if (d <= radius) return null;
            return "holds " + value + ", " + d + " from its envelope's centre " + centre + ", beyond the radius " + radius;
        }
        if (caseThree || Double.compare(value, centre) == 0) return null;
        return "holds " + value + " where its envelope's centre is " + centre + " (radius " + radius
                + "), outside an ADR-0141 case-(3) element";
    }

    private static final ThreadLocal<OldContractionMagnitudeCache> OLD_MAGNITUDE_CACHE = new ThreadLocal<>();

    private static final class OldContractionMagnitudeCache {
        final String row;
        final INDArray[] inputsRef;
        final double[][] magnitudes;

        OldContractionMagnitudeCache(String row, INDArray[] inputsRef, double[][] magnitudes) {
            this.row = row;
            this.inputsRef = inputsRef;
            this.magnitudes = magnitudes;
        }
    }

    /** Host-side |inputs| construction for {@link #oldContractionBound} on descriptor artifacts (Vulkan/TPU),
     *  avoiding per-call eager GPU kernel compilations of reduce_min/abs/cast with SOURCE_CONSTANT values. */
    private static INDArray[] hostAbsInputsForAudit(INDArray[] inputs) {
        INDArray[] absInputs = new INDArray[inputs.length];
        for (int i = 0; i < inputs.length; i++) {
            INDArray in = inputs[i];
            if (!in.dataType().isNumerical() || in.isEmpty()) {
                absInputs[i] = in;
                continue;
            }
            double[] vals = extractDoublesCOrder(in);
            boolean negativeInt = false;
            if (in.dataType().isIntType()) {
                for (double v : vals) {
                    if (v < 0.0) {
                        negativeInt = true;
                        break;
                    }
                }
            }
            DataType targetType = negativeInt ? DataType.DOUBLE : in.dataType();
            INDArray out = Nd4j.create(targetType, in.shape(), 'c');
            if (in.rank() == 0) {
                out.putScalar(0, Math.abs(vals[0]));
            } else {
                NdIndexIterator iter = new NdIndexIterator('c', in.shape());
                int idx = 0;
                while (iter.hasNext()) {
                    out.putScalar(iter.next(), Math.abs(vals[idx++]));
                }
            }
            absInputs[i] = out;
        }
        return absInputs;
    }

    /** Evaluates {@code magnitudeOp} on the CPU reference lane so descriptor-artifact audits never trigger
     *  eager GPU compilations solely to print the informational {@code oldBoundAtWorst=} line. */
    private static double[][] evaluateMagnitudeOnReferenceLane(CatalogRow c, INDArray[] inputs) {
        OldContractionMagnitudeCache cached = OLD_MAGNITUDE_CACHE.get();
        if (cached != null && cached.inputsRef == inputs && cached.row.equals(c.build.row)) {
            return cached.magnitudes;
        }
        INDArray[] absInputs = hostAbsInputsForAudit(inputs);
        DynamicCustomOp magnitudeOp = buildEagerOp(c, absInputs);
        OpContext ctx = KernelCatalogConstruction.eagerContextWithOutputs(magnitudeOp);
        try {
            String verdict = Nd4j.getNativeOps().evaluateOpOnReferenceLane(null, magnitudeOp.opHash(),
                    ctx.contextPointer());
            if (!verdict.isEmpty()) {
                throw new IllegalStateException("reference lane declined magnitude audit: " + verdict);
            }
            List<INDArray> outs = ctx.getOutputArrays();
            double[][] mags = new double[outs.size()][];
            for (int i = 0; i < outs.size(); i++) {
                mags[i] = extractDoublesCOrder(outs.get(i));
            }
            OLD_MAGNITUDE_CACHE.set(new OldContractionMagnitudeCache(c.build.row, inputs, mags));
            return mags;
        } finally {
            try {
                ctx.close();
            } catch (Exception ignored) {
            }
        }
    }

    /**
     * The |inputs| contraction bound a composite-envelope row was held to before (runConvolutionContractionBound's
     * own tolerance, its {@code bound()}; 0 everywhere when the engine owes native its bits), per element in C order.
     * For the acceptance audit only.
     */
    private static double[] oldContractionBound(CatalogRow c, INDArray[] inputs, INDArray expected, int outputIndex) {
        if (contractionOwesBits(c, expected.dataType())) return new double[(int) expected.length()];
        final long k = inputs.length > 1 ? inputs[1].length() : 1;
        final double unitRoundoff = MatmulContractionBound.unitRoundoff(expected.dataType());
        if (PjrtCpuOracle.activeArtifactHasNoNativeKernels()) {
            double[] mag = evaluateMagnitudeOnReferenceLane(c, inputs)[outputIndex];
            double accumulatorRoundoff = Math.min(unitRoundoff, MatmulContractionBound.FLOAT_UNIT_ROUNDOFF);
            if (k * accumulatorRoundoff >= 1.0) {
                throw new IllegalArgumentException(
                        "gamma_K is undefined for k=" + k + " at unit roundoff " + accumulatorRoundoff);
            }
            double gamma = k * accumulatorRoundoff / (1.0 - k * accumulatorRoundoff);
            double floor = unitRoundoff < MatmulContractionBound.FLOAT_UNIT_ROUNDOFF
                    ? Double.MIN_NORMAL : Float.MIN_NORMAL;
            double[] bound = new double[mag.length];
            for (int i = 0; i < mag.length; i++) {
                bound[i] = mag[i] * (2.0 * gamma) + mag[i] * (4.0 * unitRoundoff) + floor;
            }
            return bound;
        }
        INDArray[][] probeInputs = absAndFiniteInputs(inputs);
        DynamicCustomOp magnitudeOp = buildEagerOp(c, probeInputs[0]);
        DynamicCustomOp finiteMagnitudeOp = buildEagerOp(c, probeInputs[1]);
        final boolean previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        INDArray magnitude;
        INDArray finiteMagnitude;
        try {
            Nd4j.getEnvironment().allowHelpers(false);
            magnitude = Nd4j.exec(magnitudeOp)[outputIndex];
            finiteMagnitude = Nd4j.exec(finiteMagnitudeOp)[outputIndex];
        } finally {
            Nd4j.getEnvironment().allowHelpers(previousHelpers);
        }
        MatmulContractionBound.Tolerance tolerance = MatmulContractionBound.toleranceFromMagnitude(magnitude,
                finiteMagnitude, k, unitRoundoff);
        return extractDoublesCOrder(tolerance.bound());
    }

    /**
     * True for a CONVOLUTION-category row whose own {@code convolution=} expansion
     * ({@code ConvolutionExpansion}, KernelSpec.cpp's CONTRACT_ROW inventory line) runs a GEMM: im2col
     * (or col2im) around a contraction whose K order a vendor chooses -- the C++ predicate's
     * {@code convolutionExpansionRunsGemm}. Pooling folds a window or selects its maximum, im2col copies
     * and col2im sums overlapping columns, none with a GEMM, so none is a contraction: a lane owes
     * native its fold order there, and an eager vendor's averaging window is held to the AVG_POOL fold
     * envelope ({@link #assertOutputMatches}). Derived from the row's own catalog metadata, never from
     * the op's name.
     */
    private static boolean isConvolutionContraction(String row) {
        String report = catalogInventory();
        String expansion = contractField(row, sharedContractInventoryRow(report, row), "convolution");
        return expansion != null && GEMM_CONVOLUTION_EXPANSIONS.contains(expansion);
    }

    /** The {@code ConvolutionExpansion} names whose expansion runs a GEMM (ReferenceLaneHarness.cpp's
     *  {@code convolutionExpansionRunsGemm}). */
    private static final Set<String> GEMM_CONVOLUTION_EXPANSIONS = Set.of(
            "CONV_IM2COL_GEMM", "CONV_IM2COL_GEMM_BP", "DEPTHWISE_IM2COL_GEMM", "DEPTHWISE_IM2COL_GEMM_BP",
            "SEPARABLE_IM2COL_GEMM", "SEPARABLE_IM2COL_GEMM_BP", "DECONV_GEMM_COL2IM", "DECONV_GEMM_COL2IM_BP");

    /**
     * The magnitude M of an averaging-window fold ({@code FoldMagnitude}'s AVG_POOL: the pooling op on
     * |x|): {@code c}'s own op, rebuilt the way the real call was ({@link #buildEagerOp}) over the absolute
     * value of every operand and run natively, read at {@code outputIndex}. For the gradient this is each
     * element's sum of |g| shares of the windows that cover it.
     */
    private static INDArray windowFoldMagnitude(CatalogRow c, INDArray[] inputs, int outputIndex) {
        DynamicCustomOp magnitudeOp = buildEagerOp(c, absAndFiniteInputs(inputs)[0]);
        final boolean previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        try {
            Nd4j.getEnvironment().allowHelpers(false);
            return Nd4j.exec(magnitudeOp)[outputIndex];
        } finally {
            Nd4j.getEnvironment().allowHelpers(previousHelpers);
        }
    }

    /**
     * The tap count of {@code c}'s pooling window: the product of its kernel extents, the leading
     * spatial-rank iArguments of every pooling row (kH, kW for a 2D pool; kD, kH, kW for a 3D one), the
     * spatial rank being the data operand's rank less its batch and channel axes. A forward output folds
     * that many elements and a gradient element at most that many windows.
     */
    private static long windowTaps(CatalogRow c, INDArray[] inputs) {
        final long[] iArgs = KernelCatalogConstruction.iArgValuesFor(c);
        final int spatialRank = inputs[0].rank() - 2;
        if (spatialRank < 1 || iArgs.length < spatialRank) {
            throw new AssertionError(c + ": no pooling window to hold the AVG_POOL fold envelope to (data rank "
                    + inputs[0].rank() + ", " + iArgs.length + " iArguments)");
        }
        long taps = 1;
        for (int d = 0; d < spatialRank; d++) taps *= iArgs[d];
        return taps;
    }

    /**
     * Whether the contraction {@code c} computes owes native's result its bits (ADR-0184 decision 5): only when the
     * engine under test and native both fold in the framework's own order ({@link ContractionUlp#oweBits}). Each order
     * is read off a registration, never off a per-engine table: a lane's {@code ENGINE_CONTRACTION_ORDER} ({@link
     * LaneUnderTest#coverageEngineName}), {@link ContractionUlp.Order#VENDOR} for a {@link DelegationCatalogRow}, and
     * native's {@code NATIVE_CONTRACTION_ORDER} for {@code outputType}. {@code false}, so the call is held to the
     * worst-case envelope at its own K, also when no engine is under test (a row with neither a lane nor a vendor:
     * native against a reference evaluation) or when the output is not a floating type the envelope is stated for.
     */
    private static boolean contractionOwesBits(CatalogRow c, DataType outputType) {
        if (!ContractionUlp.hasDeclaredDtype(outputType)) return false;
        final String report = ContractionUlp.inventoryReport();
        final ContractionUlp.Order engine;
        if (c instanceof DelegationCatalogRow) {
            engine = ContractionUlp.Order.VENDOR;
        } else if (c.lane != null) {
            engine = ContractionUlp.laneOrder(c.lane.coverageEngineName, report);
        } else {
            return false;
        }
        return ContractionUlp.oweBits(engine, ContractionUlp.nativeOrder(outputType, report));
    }

    /** Whether {@code family} is a plain reduction, whose magnitude {@link #reductionFoldMagnitude} computes from the
     *  row's input and reduced axes alone. */
    private static boolean isReductionFold(FoldUlp.Family family) {
        return family == FoldUlp.Family.SUM || family == FoldUlp.Family.MEAN || family == FoldUlp.Family.PROD
                || family == FoldUlp.Family.NORM1 || family == FoldUlp.Family.NORM2
                || family == FoldUlp.Family.SUM_SQUARES || family == FoldUlp.Family.MEAN_SQUARES;
    }

    /** The magnitude M of a reduction fold of {@code x} over {@code dims} ({@link FoldMagnitude}); {@code family}
     *  must satisfy {@link #isReductionFold}. */
    private static INDArray reductionFoldMagnitude(FoldUlp.Family family, INDArray x, long[] dims) {
        switch (family) {
            case SUM:
            case NORM1:
                return FoldMagnitude.absSum(x, false, dims);
            case MEAN:
                return FoldMagnitude.absMean(x, false, dims);
            case PROD:
                return FoldMagnitude.absProduct(x, false, dims);
            case NORM2:
                return FoldMagnitude.l2Norm(x, false, dims);
            case SUM_SQUARES:
                return FoldMagnitude.sumSquares(x, false, dims);
            case MEAN_SQUARES:
                return FoldMagnitude.meanSquares(x, false, dims);
            default:
                throw new IllegalArgumentException(family + " is not a reduction fold");
        }
    }

    /**
     * A FOLD row whose engine and native do not owe each other their bits ({@link FoldUlp#oweBits}), held to the
     * envelope {@code ceiling(n) * M} at the row's own fold length: an averaging window, a plain reduction and an
     * RMS_NORM row through their {@link FoldMagnitude} helpers. A family this comparison computes no magnitude for
     * passes only when the result is native's bit for bit (inside every envelope) and otherwise FAILS naming the
     * helper it lacks, never a bound of its own.
     */
    private static void assertFoldEnvelope(CatalogRow c, String engine, FoldUlp.Family family, String context,
                                           INDArray[] inputs, INDArray expected, ExpectedSide side, INDArray actual,
                                           int outputIndex) {
        if (family == FoldUlp.Family.AVG_POOL) {
            assertFoldMatchesNative(engine, family, context, expected, actual,
                    windowFoldMagnitude(c, inputs, outputIndex), windowTaps(c, inputs), 0.0);
            return;
        }
        if (isReductionFold(family)) {
            final long[] dims = foldedAxesOf(c, inputs, expected);
            assertFoldMatchesNative(engine, family, context, expected, actual,
                    reductionFoldMagnitude(family, inputs[0], dims), foldLength(inputs[0], dims), 0.0);
            return;
        }
        final long rowLength = inputs[0].size(inputs[0].rank() - 1);
        if (family == FoldUlp.Family.RMS_NORM) {
            assertFoldMatchesNative(engine, family, context, expected, actual, rmsNormFoldMagnitude(c, inputs),
                    rowLength, 0.0);
            return;
        }
        if (family == FoldUlp.Family.L2_NORMALIZE) {
            // llm_norm_moe_ops.cpp: x / sqrt(sum x^2 + eps) along the last axis, eps T_ARG(0), 1e-12 by default.
            assertFoldMatchesNative(engine, family, context, expected, actual,
                    FoldMagnitude.l2Normalize(inputs[0], tArgOr(c, 0, 1e-12)), rowLength, 0.0);
            return;
        }
        if ((family == FoldUlp.Family.LAYER_NORM_BP || family == FoldUlp.Family.LAYER_NORM_BP_STORED)
                && inputs.length >= 3) {
            assertLayerNormBackwardFold(c, engine, family, context, inputs, expected, actual, outputIndex);
            return;
        }
        if (family == FoldUlp.Family.SOFTMAX || family == FoldUlp.Family.LOG_SOFTMAX) {
            final long axis = iArgOr(c, 0, -1);
            final int resolved = (int) (axis < 0 ? inputs[0].rank() + axis : axis);
            final long n = resolved >= 0 && resolved < inputs[0].rank() ? inputs[0].size(resolved) : rowLength;
            final INDArray magnitude = family == FoldUlp.Family.SOFTMAX
                    ? FoldMagnitude.magnitudeOfResult(expected)
                    : FoldMagnitude.onePlusMagnitudeOfResult(expected);
            assertFoldMatchesNative(engine, family, context, expected, actual, magnitude, n, 0.0);
            return;
        }
        if (family == FoldUlp.Family.LRN) {
            // lrn / lrn_bp: depth is I_ARG(0) (default 5 -> window 2*depth+1),
            // bias is T_ARG(0) (default 1.0), alpha is T_ARG(1) (default 1.0), beta is T_ARG(2) (default 0.75).
            final long depth = iArgOr(c, 0, 5);
            final double bias = tArgOr(c, 0, 1.0);
            final double alpha = tArgOr(c, 1, 1.0);
            final double beta = tArgOr(c, 2, 0.75);
            final INDArray magnitude = "lrn_bp".equals(c.build.row) && inputs.length >= 2
                    ? FoldMagnitude.lrnBackward(inputs[0], inputs[1], depth, bias, alpha, beta)
                    : FoldMagnitude.magnitudeOfResult(expected);
            assertFoldMatchesNative(engine, family, context, expected, actual, magnitude, 2.0 * depth + 1.0, beta);
            return;
        }
        if (family == FoldUlp.Family.RECURRENCE && inputs.length >= 3) {
            final INDArray x = inputs[0];
            final boolean isGru = "gru".equals(c.build.row);
            final INDArray wx = isGru && inputs.length >= 4 ? inputs[2] : inputs[1];
            final INDArray wr = isGru && inputs.length >= 4 ? inputs[3] : inputs[2];
            final INDArray b = isGru ? (inputs.length > 4 ? inputs[4] : null)
                    : (inputs.length > 3 ? inputs[3] : null);
            if (wx != null && wr != null && wx.rank() >= 2 && wr.rank() >= 2) {
                final double step;
                final long k;
                if (wr.rank() == 3) {
                    double maxStep = 0.0;
                    for (int d = 0; d < wr.size(0); d++) {
                        maxStep = Math.max(maxStep, FoldMagnitude.recurrenceStep(
                                wr.slice(d).transpose(), wx.slice(d).transpose(), x,
                                b == null ? null : b.slice(d)));
                    }
                    step = maxStep;
                    k = wx.size(1) + wr.size(1);
                } else {
                    step = FoldMagnitude.recurrenceStep(wr.transpose(), wx.transpose(), x, b);
                    k = wx.size(0) + wr.size(0);
                }
                final boolean isNts = !isGru && iArgOr(c, 0, 0) == 1;
                final long seqLen = isNts && x.rank() >= 2 ? x.size(1) : x.size(0);
                final INDArray magnitude = Nd4j.zeros(DataType.DOUBLE, expected.shape()).addi(step);
                assertFoldMatchesNative(engine, family, context, expected, actual, magnitude, k, seqLen);
                return;
            }
        }
        try {
            assertRawBitExact(context, expected, actual, side.label(), side.actualLabel(), side.nativeSuffix(expected));
        } catch (AssertionError notBitExact) {
            throw new AssertionError(context + ": row '" + c.build.row + "' is a " + family + " fold that '"
                    + engine + "' orders itself, held to the envelope relative to the fold's magnitude M, which this "
                    + "catalog comparison computes only for a reduction, an averaging window or an RMS_NORM row; "
                    + "compare it through assertFoldMatchesNative with the FoldMagnitude helper of " + family,
                    notBitExact);
        }
    }

    /**
     * The magnitude M of an RMS_NORM row ({@link FoldMagnitude#rmsNorm}) over the operands of its op's own contract
     * (llm_ops.cpp): rms_norm normalizes {@code x [, gamma]}; skip_rms_norm normalizes {@code input + skip [+ bias]}
     * with gamma its third operand. The epsilon is T_ARG(0), 1e-5 when the row passes none (both ops' default).
     */
    private static INDArray rmsNormFoldMagnitude(CatalogRow c, INDArray[] inputs) {
        final double epsilon = tArgOr(c, 0, 1e-5);
        if (inputs.length >= 3) {
            INDArray x = inputs[0].castTo(DataType.DOUBLE).add(inputs[1].castTo(DataType.DOUBLE));
            if (inputs.length > 3 && inputs[3] != null) x = x.add(inputs[3].castTo(DataType.DOUBLE));
            return FoldMagnitude.rmsNorm(x, inputs[2], null, epsilon);
        }
        return FoldMagnitude.rmsNorm(inputs[0], inputs.length > 1 ? inputs[1] : null, null, epsilon);
    }

    /**
     * A layer-norm backward row held to the fold envelope (FoldUlpBounds.h LAYER_NORM_BP / LAYER_NORM_BP_STORED), for
     * every output and layout. fused_layer_norm_bp (fused_llm_ops.cpp) is (input, gain, gradOut [, bias]), normalized
     * and gained along the last axis, eps T_ARG(0) (1e-5). layer_norm_bp (layer_norm.cpp:123-236) is (input, gain,
     * [bias], gradOut), normalized over its axis IArguments (every axis with none), gained along dimC (bArg 0 isNCHW,
     * true by default: axis 1, else the last), eps fixed at 1e-5. Output 0 folds each normalized group (n); the gain
     * and bias gradients fold the R elements of a channel and are held at N = max(R, n) and R.
     */
    private static void assertLayerNormBackwardFold(CatalogRow c, String engine, FoldUlp.Family family, String context,
                                                    INDArray[] inputs, INDArray expected, INDArray actual,
                                                    int outputIndex) {
        final boolean stored = family == FoldUlp.Family.LAYER_NORM_BP_STORED;
        final INDArray x = inputs[0];
        final int rank = x.rank();
        final INDArray gain = inputs[1];
        final INDArray gradOut = stored ? inputs[inputs.length - 1] : inputs[2];
        final long[] normAxes;
        final int gainAxis;
        final double epsilon;
        if (stored) {
            final long[] axes = KernelCatalogConstruction.iArgValuesFor(c);
            normAxes = new long[axes.length == 0 ? rank : axes.length];
            for (int i = 0; i < normAxes.length; i++) {
                normAxes[i] = axes.length == 0 ? i : (axes[i] < 0 ? axes[i] + rank : axes[i]);
            }
            final boolean nchw = c.sample.bArgs.length == 0 || c.sample.bArgs[0];
            gainAxis = nchw ? 1 : rank - 1;
            epsilon = 1e-5;
        } else {
            normAxes = new long[]{rank - 1};
            gainAxis = rank - 1;
            epsilon = tArgOr(c, 0, 1e-5);
        }
        long group = 1;
        for (long axis : normAxes) group *= x.size((int) axis);
        final long perChannel = x.length() / Math.max(1L, x.size(gainAxis));
        final INDArray magnitude;
        final long n;
        switch (outputIndex) {
            case 0:
                magnitude = FoldMagnitude.layerNormInputGradient(x, gain, gainAxis, gradOut, normAxes, epsilon, stored);
                n = group;
                break;
            case 1:
                magnitude = FoldMagnitude.layerNormGainGradient(x, gain, gainAxis, gradOut, normAxes, epsilon, stored);
                n = Math.max(perChannel, group);
                break;
            case 2: {
                final long[] others = new long[rank - 1];
                for (int d = 0, k = 0; d < rank; d++) if (d != gainAxis) others[k++] = d;
                magnitude = FoldMagnitude.absSum(gradOut, false, others);
                n = perChannel;
                break;
            }
            default:
                throw new AssertionError(context + ": a layer-norm backward row has no output " + outputIndex);
        }
        assertFoldMatchesNative(engine, family, context, expected, actual, magnitude, n, 0.0);
    }

    /** The row's T_ARG({@code index}) as the call passes it ({@link KernelCatalogConstruction#tArgDefaultsFor}), or
     *  {@code fallback}, the op's own default, when the row passes none there. */
    private static double tArgOr(CatalogRow c, int index, double fallback) {
        final double[] tArgs = KernelCatalogConstruction.tArgDefaultsFor(c);
        return tArgs.length > index ? tArgs[index] : fallback;
    }

    /** The row's I_ARG({@code index}) as the call passes it ({@link KernelCatalogConstruction#iArgValuesFor}), or
     *  {@code fallback}, the op's own default, when the row passes none there. */
    private static long iArgOr(CatalogRow c, int index, long fallback) {
        final long[] iArgs = KernelCatalogConstruction.iArgValuesFor(c);
        return iArgs.length > index ? iArgs[index] : fallback;
    }

    /**
     * The axes of inputs[0] a reduction call folded. When the result keeps every dimension (keepDims), they are read
     * off the call itself: each axis the result holds at extent 1 and the operand does not (an axis of extent 1 folds
     * nothing either way). That covers a row whose axis convention is not an axis IArgument (mean_square: the last
     * axis, with keepDims its IArg 0). Otherwise {@link #reduceDimensionsOf}.
     */
    private static long[] foldedAxesOf(CatalogRow c, INDArray[] inputs, INDArray expected) {
        final INDArray x = inputs[0];
        if (expected.rank() != x.rank() || x.rank() == 0) return reduceDimensionsOf(c, inputs);
        final List<Long> folded = new ArrayList<>();
        for (int d = 0; d < x.rank(); d++) {
            if (expected.size(d) == 1 && x.size(d) != 1) folded.add((long) d);
        }
        final long[] dims = new long[folded.size()];
        for (int i = 0; i < dims.length; i++) dims[i] = folded.get(i);
        return dims;
    }

    /** The elements folded per output of a reduction of {@code x} over {@code dims}. */
    private static long foldLength(INDArray x, long[] dims) {
        long n = 1;
        for (long d : dims) n *= x.size((int) d);
        return n;
    }

    /**
     * The fold share of a comparison (ADR-0184 decision 5, FoldUlpBounds.h, the sibling of {@link
     * #assertContractionDeclared}): {@code true} when {@code family} is a fold whose two sides do not owe each other
     * their bits ({@link FoldUlp#oweBits}: the engine's fold order or native's is VENDOR, or a recurrence's
     * contractions do not owe theirs) and {@code actual} was held to the envelope {@code ceiling(n, aux) * M}
     * ({@link FoldMagnitude#envelopeBound}), so the comparison is complete. {@code false} when there is no fold
     * family, the output dtype carries no unit, or both folds are the framework's: the engine owes native its bits,
     * so the caller's bit-exact rule stands. FAILS when the inventory states no fold order for {@code engine}, or the
     * comparison needs the envelope and this call states no magnitude to hold {@code actual} to.
     *
     * @param magnitude the fold's {@code M} shaped like {@code expected} (a {@link FoldMagnitude} helper), or
     *                  {@code null} when the caller states none
     * @param n         the fold length (elements folded per output, a window, or K of a recurrence)
     * @param aux       the LRN beta, or the recurrence's step count; 0 for every other family
     */
    private static boolean assertFoldDeclared(String engine, FoldUlp.Family family, String context,
                                              INDArray expected, INDArray actual, INDArray magnitude, double n,
                                              double aux) {
        return assertFoldDeclared(engine, family, context, expected, actual, magnitude, n, aux, 0.0, null,
                family == null ? 0 : family.epilogueRoundings());
    }

    /**
     * {@link #assertFoldDeclared} plus a declared vendor leaf share: {@code leafUlp} ULP of the output (a
     * {@link #delegationUlpBound} figure) added to the envelope as {@code leafUlp * unit(dtype) * M}, which holds
     * because a result's own ULP is at most {@code unit * |result| <= unit * M} for every fold family's M. When the two
     * folds owe each other their bits the leaf share alone bounds the comparison (the vendor still evaluates its own
     * transcendental); with no share and owed bits this returns {@code false} and the caller's bit-exact rule stands.
     */
    private static boolean assertFoldDeclared(String engine, FoldUlp.Family family, String context,
                                              INDArray expected, INDArray actual, INDArray magnitude, double n,
                                              double aux, double leafUlp, String leafSource,
                                              int epilogueRoundings) {
        if (family == null || !ContractionUlp.hasDeclaredDtype(expected.dataType())) return false;
        final String report = catalogInventory();
        final boolean oweBits = FoldUlp.oweBits(engine, family, expected.dataType(), report);
        if (oweBits && !(leafUlp > 0.0)) return false;
        final String leafLabel = leafUlp > 0.0 ? " + declared vendor leaf share " + leafUlp + " ULP (" + leafSource + ")"
                : "";
        final String label = engine + "/" + family + "/" + expected.dataType() + " "
                + FoldUlp.engineOrder(engine, report) + " vs native " + FoldUlp.nativeOrder(report)
                + (oweBits ? " (folds owe bits)" : " fold envelope")
                + (epilogueRoundings > family.epilogueRoundings() ? " at vendor k=" + epilogueRoundings : "")
                + leafLabel;
        if (magnitude == null) {
            throw new AssertionError(context + ": " + label + " bounds the deviation relative to the magnitude M of "
                    + "the " + family + " fold, but this call states no magnitude to hold the result to. Pass the "
                    + "FoldMagnitude helper of " + family + " and the fold length to the overload that takes them");
        }
        assertArrayEquals(expected.shape(), actual.shape(), context + ": shape");
        assertEquals(expected.dataType(), actual.dataType(), context + ": dtype");
        final INDArray m = magnitude.castTo(DataType.DOUBLE).reshape(expected.shape());
        INDArray bound = oweBits ? Nd4j.zeros(DataType.DOUBLE, expected.shape())
                : FoldMagnitude.envelopeBound(family, expected.dataType(), magnitude, n, aux, epilogueRoundings)
                        .reshape(expected.shape());
        if (leafUlp > 0.0) bound = bound.add(m.mul(leafUlp * ContractionUlp.unit(expected.dataType())));
        MatmulContractionBound.assertWithin(context + " [" + label + "]", expected, actual, bound);
        return true;
    }

    /**
     * A vendor fold that also evaluates a transcendental with its own library (an eager oneDNN softmax: its jit exp)
     * against native's: the fold envelope of {@link #assertFoldMatchesNative} plus the row's declared delegation leaf
     * share on {@code vendorEngine} ({@link #delegationUlpBound}, the same read {@code leafUlpBound} makes for a
     * delegation catalog row). Bit-exact when the folds owe bits and the row declares no share.
     *
     * @param engine       the fold-table engine ({@link ContractionUlp#helperEngine} of the vendor)
     * @param vendorEngine the vendor's {@code DeviceProfile::engine} string the COVERAGE_DELEGATION_ULP lines name
     * @param row          the catalog row the vendor primitive serves
     */
    public static void assertVendorFoldMatchesNative(String engine, String vendorEngine, String row,
                                                     FoldUlp.Family family, String context, INDArray expected,
                                                     INDArray actual, INDArray magnitude, double n, double aux) {
        final String report = catalogInventory();
        final double leafUlp = composedTranscendentalUlpBound(vendorEngine, row, report);
        final int vendorRoundings = delegationFoldRoundings(vendorEngine, row, report);
        final int epilogueRoundings = Math.max(family.epilogueRoundings(), vendorRoundings);
        if (!assertFoldDeclared(engine, family, context, expected, actual, magnitude, n, aux, leafUlp,
                "COVERAGE_DELEGATION_ULP " + row + " " + vendorEngine, epilogueRoundings)) {
            assertBitExact(context, expected, actual);
        }
    }

    private static final Pattern COVERAGE_DELEGATION_FOLD_ROUNDINGS =
            Pattern.compile("^COVERAGE_DELEGATION_FOLD_ROUNDINGS (\\S+) (\\S+) (\\d+)$", Pattern.MULTILINE);

    /** The vendor fold's own declared per-side epilogue rounding count for {@code row} on {@code vendorEngine}
     *  (the catalog's {@code COVERAGE_DELEGATION_FOLD_ROUNDINGS <device> <row> <k>} line), {@code 0} when it
     *  declares none: the fold family's count stands. */
    private static int delegationFoldRoundings(String vendorEngine, String row, String report) {
        Matcher m = COVERAGE_DELEGATION_FOLD_ROUNDINGS.matcher(report);
        while (m.find()) {
            if (m.group(1).equals(vendorEngine) && m.group(2).equals(row)) return Integer.parseInt(m.group(3));
        }
        return 0;
    }

    /**
     * The dimensions of inputs[0] a REDUCTION row reduces over: the axis IArguments the harness passes the op
     * ({@link KernelCatalogConstruction#iArgValuesFor}, the same values addIArgument receives), negative axes counted
     * from the end. With none (every REDUCTION row today, KernelSpecLaneRowParityTest.java:211-220), BaseReduceOp's
     * documented default reduces every dimension.
     */
    private static long[] reduceDimensionsOf(CatalogRow c, INDArray[] inputs) {
        final int rank = inputs[0].rank();
        final long[] axes = KernelCatalogConstruction.iArgValuesFor(c);
        if (axes.length == 0) {
            final long[] dims = new long[rank];
            for (int i = 0; i < rank; i++) dims[i] = i;
            return dims;
        }
        final long[] dims = new long[axes.length];
        for (int i = 0; i < axes.length; i++) dims[i] = axes[i] < 0 ? axes[i] + rank : axes[i];
        return dims;
    }

    /**
     * A vendor's FOLD (a reduction, a normalization row, a pooling or LRN window, a recurrence) against native's, for
     * a caller that knows the vendor's own fold ran: an eager helper, or a delegation lane.
     * {@code engine} is the table's spelling ({@link LaneUnderTest#coverageEngineName},
     * or {@link ContractionUlp#helperEngine} of an eager vendor). Bit-exact when the engine's fold order and native's
     * are both FRAMEWORK ({@link FoldUlp#oweBits}), else held to the envelope {@code ceiling(n, aux) * M}.
     */
    public static void assertFoldMatchesNative(String engine, FoldUlp.Family family, String context, INDArray expected,
                                               INDArray actual, INDArray magnitude, double n, double aux) {
        if (!assertFoldDeclared(engine, family, context, expected, actual, magnitude, n, aux)) {
            assertBitExact(context, expected, actual);
        }
    }

    /**
     * Whether a call of {@code row} on lane {@code engine} at output {@code dtype} is a plain reduction fold whose
     * comparison is the fold envelope: {@code row} is a reduction family ({@link FoldUlp#familyOfRow}, {@link
     * #isReductionFold}), {@code dtype} carries a unit, and the engine's declared fold order and native's do not owe
     * each other their bits ({@link FoldUlp#oweBits}). The rule this class's own fold branch applies to a catalog row,
     * read from the lane's declaration, never its name. {@code false} for a lane with no engine name.
     */
    static boolean isLaneReductionFold(String engine, String row, DataType dtype) {
        if (engine == null) return false;
        final String report = catalogInventory();
        final FoldUlp.Family family = FoldUlp.familyOfRow(row, report);
        return family != null && isReductionFold(family) && ContractionUlp.hasDeclaredDtype(dtype)
                && !FoldUlp.oweBits(engine, family, dtype, report);
    }

    /**
     * A reduction of {@code operand} over {@code dims} on lane {@code engine} ({@link #isLaneReductionFold} holds),
     * held to the envelope {@code ceiling(n) * M} at the fold's own length: {@link #assertFoldMatchesNative} with the
     * magnitude and length the catalog's own fold branch computes for a reduction ({@link #reductionFoldMagnitude},
     * {@link #foldLength}).
     */
    static void assertLaneReductionFold(String engine, String row, String context, INDArray operand, long[] dims,
                                        INDArray expected, INDArray actual) {
        final FoldUlp.Family family = FoldUlp.familyOfRow(row, catalogInventory());
        if (family == null || !isReductionFold(family)) {
            fail(context + ": row '" + row + "' is no reduction fold, so it has no reduction envelope");
        }
        assertFoldMatchesNative(engine, family, context, expected, actual,
                reductionFoldMagnitude(family, operand, dims), foldLength(operand, dims), 0.0);
    }

    static boolean isLaneSoftmaxFold(String engine, String row, DataType dtype) {
        if (engine == null) return false;
        final String report = catalogInventory();
        final FoldUlp.Family family = FoldUlp.familyOfRow(row, report);
        return family == FoldUlp.Family.SOFTMAX && ContractionUlp.hasDeclaredDtype(dtype)
                && !FoldUlp.oweBits(engine, family, dtype, report);
    }

    static void assertLaneSoftmaxFold(String engine, String context, INDArray operand,
                                      INDArray expected, INDArray actual) {
        final long rowLength = operand.size(operand.rank() - 1);
        assertFoldMatchesNative(engine, FoldUlp.Family.SOFTMAX, context, expected, actual,
                FoldMagnitude.magnitudeOfResult(expected), rowLength, 0.0);
    }

    /** The table's engine of an eager vendor named by its {@code DeviceProfile::engine} string; FAILS when the
     *  report carries no alias for it. */
    private static String helperEngineOf(String vendorEngine, String context) {
        final String helper = ContractionUlp.helperEngine(vendorEngine, ContractionUlp.inventoryReport());
        if (helper == null) {
            throw new AssertionError(context + ": no CONTRACTION_HELPER_ENGINE alias for the vendor engine '"
                    + vendorEngine + "': ContractionUlpBounds.h contractionHelperAliases() maps each eager "
                    + "vendor's DeviceProfile::engine to the engine its contraction and fold ULP are declared for");
        }
        return helper;
    }

    /** The first of {@code rows} (by registered name or alias) that is a K-contraction row -- a MATMUL row, or a
     *  CONVOLUTION row whose own expansion is a real contraction ({@link #isContractionCategory}) -- or {@code
     *  null} when none is. */
    private static String firstContractionRow(List<String> rows) {
        for (String row : rows) {
            final KernelSpecContract contract = KernelSpecContract.contract(row);
            if (contract != null && isContractionCategory(contract.getCategory(), contract.getName())) {
                return contract.getName();
            }
        }
        return null;
    }

    /**
     * The K-contraction share of a comparison made by row name: {@code true} when {@code rows} hold a contraction that
     * does not owe native its bits and {@code actual} was held to the worst-case envelope at its own K ({@code
     * magnitude}, M of the contraction shaped like {@code expected}, and {@code k}, its term count: {@link
     * MatmulContractionBound#magnitude}, {@link MatmulContractionBound#contractionLength}), so the comparison is
     * complete. {@code false} when {@code rows} hold no contraction, the output is not a floating type the envelope is
     * stated for, or {@code engine} ({@link ContractionUlp#engineOrder}) and native both fold in the framework's own
     * order ({@link ContractionUlp#oweBits}): the caller's bit-exact rule stands. FAILS when the envelope applies and
     * this call states no magnitude.
     */
    private static boolean assertContractionDeclared(String engine, List<String> rows, String context,
                                                     INDArray expected, INDArray actual, INDArray magnitude, long k) {
        final String contractionRow = firstContractionRow(rows);
        if (contractionRow == null || !ContractionUlp.hasDeclaredDtype(expected.dataType())) return false;
        final String report = ContractionUlp.inventoryReport();
        final ContractionUlp.Order order = ContractionUlp.engineOrder(engine, report);
        if (ContractionUlp.oweBits(order, ContractionUlp.nativeOrder(expected.dataType(), report))) return false;
        if (magnitude == null) {
            throw new AssertionError(context + ": row '" + contractionRow + "' is a K-contraction that engine '" + engine
                    + "' (" + order + " order) and native do not both fold in the framework's order, so it is held to "
                    + "the worst-case envelope relative to M = |alpha| sum|x||y|, but this call states no magnitude to "
                    + "hold the result to. Pass MatmulContractionBound.magnitude(...) and the term count K to the "
                    + "overload that takes them, or compare the contraction through assertContractionBound");
        }
        assertArrayEquals(expected.shape(), actual.shape(), context + ": shape");
        assertEquals(expected.dataType(), actual.dataType(), context + ": dtype");
        MatmulContractionBound.assertWithin(
                context + " [" + engine + " " + order + " order: worst-case contraction envelope at K=" + k + "]",
                expected, actual, MatmulContractionBound.boundFromMagnitude(magnitude, k,
                        MatmulContractionBound.unitRoundoff(expected.dataType())));
        return true;
    }

    /**
     * The catalog inventory every declared fact below is read from: {@code CONTRACT_ROW}, {@code
     * ENGINE_FMA_POLICY}, {@code CONTRACT_ROW_ULP}, the vendor-transcendental lines ({@code
     * ENGINE_TRANSCENDENTAL_EVALUATOR}, {@code TRANSCENDENTAL_ULP}, {@code CONTRACT_ROW_VENDOR_ULP}, read
     * by {@link TranscendentalUlp}) and the {@code COVERAGE_DELEGATION_*} lines.
     * {@code NativeOps#kernelSpecCatalogInventoryReport} renders exactly those, on each call (the
     * delegation ULP lines are the native report's declared bounds), without the
     * catalog cross-check and lane sweep that {@code kernelSpecCatalogReport()} re-runs per call --
     * a comparison is made once per case, so that report cost a full catalog check per case.
     */
    /** {@link LinalgErrorBound}: every element of {@code actual} within its own bound of {@code expected}; equal
     *  values (NaN with NaN) agree. {@code bounds} has one entry per element of {@code expected}. */
    private static void assertWithinLinalgBound(String context, String kind, int outputIndex, double[] bounds,
                                                INDArray expected, ExpectedSide side, INDArray actual, double u) {
        final double[] e = expected.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        final double[] a = actual.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        if (bounds.length != e.length)
            fail(context + ": " + kind + " output " + outputIndex + " has " + e.length + " elements but "
                    + bounds.length + " bounds");
        for (int i = 0; i < e.length; i++) {
            if (Double.compare(e[i], a[i]) == 0 || e[i] == a[i]) continue;
            final double diff = Math.abs(e[i] - a[i]);
            if (!(diff <= bounds[i]))
                fail(context + " [" + side.label() + " vs " + side.actualLabel() + ", " + kind + " output "
                        + outputIndex + " bound " + LinalgErrorBound.describe(kind, outputIndex) + "]: element " + i
                        + " " + side.label() + "=" + e[i] + " " + side.actualLabel() + "=" + a[i] + " |diff|=" + diff
                        + " > bound=" + bounds[i] + " (u=" + u + ")");
        }
    }

    private static volatile String catalogInventory;
    private static volatile Map<String, String> contractRowsByName;
    private static final Pattern CONTRACT_ROW_LINE =
            Pattern.compile("^CONTRACT_ROW \"([^\"]+)\" ([^\r\n]*)$", Pattern.MULTILINE);

    private static String catalogInventory() {
        String inventory = catalogInventory;
        if (inventory == null) {
            inventory = Nd4j.getNativeOps().kernelSpecCatalogInventoryReport();
            if (inventory.startsWith("CATALOG_INVENTORY_ERROR")) fail(inventory);
            catalogInventory = inventory;
        }
        return inventory;
    }

    private static String cachedContractInventoryRow(String row) {
        Map<String, String> rows = contractRowsByName;
        if (rows == null) {
            final Map<String, String> parsed = new HashMap<>();
            final Matcher m = CONTRACT_ROW_LINE.matcher(catalogInventory());
            while (m.find()) parsed.put(m.group(1), m.group(2));
            contractRowsByName = parsed;
            rows = parsed;
        }
        return rows.get(row);
    }

    private static final Pattern ENGINE_FMA_POLICY =
            Pattern.compile("^ENGINE_FMA_POLICY (\\S+) (\\S+)$", Pattern.MULTILINE);

    /**
     * True when {@code lane}'s own registered native arithmetic policy is {@code
     * NativeFmaPolicy::VENDOR_DECIDES} (FmaSumContraction.h): the target's own code generator, not
     * this framework, decides whether a product-fed sum contracts into one rounding, so native and
     * compiled can legitimately diverge within NumericsPermission.h's declared bound. Read from
     * {@code report}'s own {@code ENGINE_FMA_POLICY <engine> <policy>} line
     * (KernelSpecConsistency.cpp's {@code formatKernelSpecCatalogReport}, which reads each lane's
     * own registered {@code LaneTableTraits::fmaPolicy} directly -- never a second, hand-maintained
     * {@code {MLX, TPU, ANDROID_NNAPI}} table here), keyed by {@link LaneUnderTest#coverageEngineName}
     * the same way every other per-engine coverage fact in this file is matched. Every lane whose
     * own registered policy is {@code SEPARATE} or {@code CONTRACT_ONE_PRODUCT} matches this
     * harness's own reference oracle's arithmetic exactly for every admitted shape (ADR-0141
     * "Bounded-numerics admission", Section 1's oracle table -- CPU's oracle also
     * compiles {@code -ffp-contract=off}, CUDA's also compiles {@code --fmad=false}), so every cell
     * on those lanes stays raw-bit exact and is never routed here; a lane absent from the report
     * (not registered in this build) also returns {@code false}.
     */
    private static boolean isVendorDecidesFmaLane(LaneUnderTest lane, String report) {
        Matcher m = ENGINE_FMA_POLICY.matcher(report);
        while (m.find()) {
            if (m.group(1).equals(lane.coverageEngineName)) return "VENDOR_DECIDES".equals(m.group(2));
        }
        return false;
    }

    private static final Pattern COVERAGE_DELEGATION_FMA_POLICY =
            Pattern.compile("^COVERAGE_DELEGATION_FMA_POLICY (\\S+) (\\S+) (\\S+)$", Pattern.MULTILINE);

    /**
     * The {@link DelegationCatalogRow} counterpart of {@link #isVendorDecidesFmaLane}: true when
     * {@code vendorEngine}'s own registered {@code ProgramApiMapping.fmaPolicy}
     * (KernelTemplates.h) for {@code row} is {@code VENDOR_DECIDES} -- read from the native
     * catalog report's own {@code COVERAGE_DELEGATION_FMA_POLICY <device> <row> <policy>} line
     * (KernelSpecConsistency.cpp's {@code formatKernelSpecCatalogReport}, sourced from
     * {@code derivedDelegationNumericsFacts()}), never a second hand-maintained vendor table.
     * Keyed by (device, row), unlike {@link #isVendorDecidesFmaLane}'s per-engine-only key: two
     * DELEGATE rows on the same vendor device are two independent black-box primitives and may
     * legitimately declare different facts.
     */
    private static boolean isVendorDecidesFmaRow(String vendorEngine, String row, String report) {
        Matcher m = COVERAGE_DELEGATION_FMA_POLICY.matcher(report);
        while (m.find()) {
            if (m.group(1).equals(vendorEngine) && m.group(2).equals(row)) return "VENDOR_DECIDES".equals(m.group(3));
        }
        return false;
    }

    /**
     * True when {@code row} is admitted on {@code lane} under NumericsPermission.h's
     * bounded-deviation policy: {@code lane} declares {@code VENDOR_DECIDES} ({@link
     * #isVendorDecidesFmaLane}) AND the row's own authored body declares a product-fed sum
     * ({@code fmaSum=} on KernelSpec.cpp's CONTRACT_ROW inventory line -- {@code SINGLE_PRODUCT}
     * or {@code TWO_PRODUCT}, never {@code NONE}), read from the native catalog report the same
     * way {@link #isConvolutionContraction} already reads {@code convolution=}, not a second
     * hand-maintained list of rows. A {@code CONTRACT_ONE_PRODUCT} lane's own {@code TWO_PRODUCT}
     * row never reaches here: {@code admitFmaSum} (FmaSumContraction.cpp) declines that shape
     * outright on that policy, so the row never produces a compiled {@code actual} to compare.
     */
    private static boolean isNotSignificantFmaCell(CatalogRow c, String report) {
        if (c instanceof DelegationCatalogRow) {
            if (!isVendorDecidesFmaRow(((DelegationCatalogRow) c).vendorEngine, c.build.row, report)) return false;
            return !"NONE".equals(fmaSumShape(c.build.row, report));
        }
        return isNotSignificantFmaCell(c.lane, c.build.row, report);
    }

    /** {@link #isNotSignificantFmaCell(CatalogRow, String)} for {@code row} on {@code lane}: a composite's node row. */
    private static boolean isNotSignificantFmaCell(LaneUnderTest lane, String row, String report) {
        if (lane == null) return false;
        if (!isVendorDecidesFmaLane(lane, report)) return false;
        return !"NONE".equals(fmaSumShape(row, report));
    }

    /**
     * Whether {@code row} on {@code lane} owes native its bits under the element-wise branch of
     * {@link #assertOutputMatches}: that branch's own three shares ({@link #fmaUlpBound}, {@link #leafUlpBound}'s
     * {@link #composedTranscendentalUlpBound(LaneUnderTest, String, String)}, and the declared vendor share) all
     * zero, so that branch lands on {@link #assertRawBitExact}. A composite's node is judged by the same rule as the
     * node's own row (INC-6a8e4357f777); {@code false} without a lane.
     */
    private static boolean laneElementwiseOwesBits(LaneUnderTest lane, String row, DataType dtype, String report) {
        if (lane == null) return false;
        final double fma = isNotSignificantFmaCell(lane, row, report) ? fmaUlpBound(dtype, report) : 0.0;
        final TranscendentalUlp.RowBound vendor =
                TranscendentalUlp.rowBound(row, lane.coverageEngineName, dtype, report);
        return fma + composedTranscendentalUlpBound(lane, row, report) + (vendor == null ? 0.0 : vendor.ulp) == 0.0;
    }

    private static final Pattern CONTRACT_ROW_ULP =
            Pattern.compile("^CONTRACT_ROW_ULP (\\S+) (\\S+) (\\S+)$", Pattern.MULTILINE);

    /**
     * {@code row}'s own declared ULP bound on {@code lane} from a CHAINED composed transcendental
     * (random-gamma-ulp-root.md Section 4): the native catalog report's own {@code
     * CONTRACT_ROW_ULP <row> <engine> <bound>} line (KernelSpecConsistency.cpp's {@code
     * formatKernelSpecCatalogReport}, which walks the row's own {@code ExprGraph} body once per
     * registered lane, summing each declared-approximate leaf's own ULP bound by its downstream
     * amplification -- a constant-exponent {@code POW} or a repeated self-multiply such as {@code
     * root*root*root} multiplies; {@code ADD}/{@code SUB}/{@code MUL}/{@code DIV} glue does not),
     * keyed by {@link LaneUnderTest#coverageEngineName} the same way every other per-engine fact in
     * this file is matched. {@code 0.0} when absent: zero declared leaves (or a row with no plain
     * {@code ExprGraph} body at all -- a RANDOM row composed through {@code
     * RandomStageHooks::schedule}'s own flat instruction program, e.g. {@code random_gamma}/{@code
     * random_normal}/{@code truncated_normal}, is not walked by this mechanism yet and reports no
     * line here) means this contributes nothing to {@link #leafUlpBound}, not that the row is
     * bit-exact by claim.
     */
    private static final Pattern COVERAGE_DELEGATION_ULP =
            Pattern.compile("^COVERAGE_DELEGATION_ULP (\\S+) (\\S+) (\\S+)$", Pattern.MULTILINE);

    /**
     * The {@link DelegationCatalogRow} counterpart of {@link #composedTranscendentalUlpBound(LaneUnderTest,
     * String, String)}: {@code row}'s own declared ULP bound on vendor {@code vendorEngine} from
     * the native catalog report's own {@code COVERAGE_DELEGATION_ULP <row> <device> <bound>} line
     * (KernelSpecConsistency.cpp, sourced from {@code derivedDelegationNumericsFacts()}'s
     * {@code approximateTranscendental} mapping fact, never re-checked here. {@code 0.0} when
     * absent, same meaning as the lane-keyed overload.
     */
    private static double composedTranscendentalUlpBound(String vendorEngine, String row, String report) {
        Matcher m = COVERAGE_DELEGATION_ULP.matcher(report);
        while (m.find()) {
            if (m.group(1).equals(row) && m.group(2).equals(vendorEngine)) return Double.parseDouble(m.group(3));
        }
        return 0.0;
    }

    /**
     * The native catalog report's {@code COVERAGE_DELEGATION_UNTESTED <device> <row> <evaluator>} lines
     * (KernelSpecConsistency.cpp): a delegation row whose transcendental evaluator declares no bound at all
     * (ACL_NEON, delegated by user ruling 2026-11-25 with no ARM runner to measure it).
     */
    private static final Pattern COVERAGE_DELEGATION_UNTESTED =
            Pattern.compile("^COVERAGE_DELEGATION_UNTESTED (\\S+) (\\S+) (\\S+)$", Pattern.MULTILINE);

    private static boolean delegationUntested(String vendorEngine, String row, String report) {
        Matcher m = COVERAGE_DELEGATION_UNTESTED.matcher(report);
        while (m.find()) {
            if (m.group(1).equals(vendorEngine) && m.group(2).equals(row)) return true;
        }
        return false;
    }

    private static double composedTranscendentalUlpBound(LaneUnderTest lane, String row, String report) {
        return composedEngineUlpBound(lane.coverageEngineName, row, report);
    }

    /**
     * {@code row}'s declared delegation ULP bound on vendor {@code vendorEngine} (its {@code DeviceProfile::engine}
     * string, e.g. {@code oneDNN}): the native catalog's {@code COVERAGE_DELEGATION_ULP} line, read by the SAME function
     * {@code leafUlpBound} uses for a delegation catalog row. {@code 0.0} when the row declares none.
     */
    public static double delegationUlpBound(String vendorEngine, String row) {
        return composedTranscendentalUlpBound(vendorEngine, row, catalogInventory());
    }

    /** {@code row}'s composed share on {@code engine}: the {@code CONTRACT_ROW_ULP} line, {@code 0.0} when none. */
    static double composedEngineUlpBound(String engine, String row, String report) {
        Matcher m = CONTRACT_ROW_ULP.matcher(report);
        while (m.find()) {
            if (m.group(1).equals(row) && m.group(2).equals(engine)) return Double.parseDouble(m.group(3));
        }
        return 0.0;
    }

    /**
     * {@link #assertOutputMatches}'s declared-bound branch for a caller that holds the rows of one
     * compiled segment by name or alias instead of a {@link CatalogRow} ({@link
     * KernelPrimitiveValueTest}, whose rows are a producer and its op): {@link
     * #assertWithinDeclaredEngineBound} on {@code lane}'s own engine.
     * False, with nothing compared, when no row declares a bound on the lane: the caller's exact
     * rule then stands.
     */
    static boolean assertWithinDeclaredLaneBound(LaneUnderTest lane, List<String> rows, String context,
                                                 INDArray expected, INDArray actual) {
        return assertWithinDeclaredEngineBound(lane.coverageEngineName, rows, context, expected, actual, null);
    }

    static boolean assertWithinDeclaredLaneBound(LaneUnderTest lane, List<String> rows, String context,
                                                 INDArray expected, INDArray actual,
                                                 Supplier<DynamicCustomOp> eagerOp) {
        return assertWithinDeclaredEngineBound(lane.coverageEngineName, rows, context, expected, actual, eagerOp, 0);
    }

    static boolean assertWithinDeclaredLaneBound(LaneUnderTest lane, List<String> rows, String context,
                                                 INDArray expected, INDArray actual,
                                                 Supplier<DynamicCustomOp> eagerOp, int outputIndex) {
        return assertWithinDeclaredEngineBound(lane.coverageEngineName, rows, context, expected, actual, eagerOp,
                outputIndex);
    }

    /**
     * A lane's output against native's for a caller that holds {@code lane} and the rows it ran by name, with no
     * {@link CatalogRow} and no operand to state a contraction's magnitude from: the declared bound of those rows
     * on the lane when one exists ({@link #assertWithinDeclaredLaneBound}), bit-exact ({@link #assertBitExact})
     * when none does. When {@code rows} hold a K-contraction the lane's contraction declaration is required first
     * ({@link ContractionUlp#require}): an engine that declares nothing FAILS naming the missing declaration, an
     * engine that declares {@code 0} stays bit-exact, and an engine that declares a figure needs the magnitude
     * the overload below takes -- this one fails rather than compare it against nothing.
     */
    public static void assertLaneMatchesNative(LaneUnderTest lane, List<String> rows, String context,
                                               INDArray expected, INDArray actual) {
        assertLaneMatchesNative(lane, rows, context, expected, actual, null, 0L);
    }

    /**
     * {@link #assertLaneMatchesNative(LaneUnderTest, List, String, INDArray, INDArray)} with an eager op supplier
     * and {@code outputIndex} so composite/looping rows with declared vendor transcendentals fall back to the
     * reference-lane leaf/composite error envelope ({@link #leafEnvelopeForOp}) when the flat single-op bound
     * rejects an element.
     */
    public static void assertLaneMatchesNative(LaneUnderTest lane, List<String> rows, String context,
                                               INDArray expected, INDArray actual,
                                               Supplier<DynamicCustomOp> eagerOp, int outputIndex) {
        if (assertContractionDeclared(lane.coverageEngineName, rows, context, expected, actual, null, 0L)) return;
        if (!assertWithinDeclaredLaneBound(lane, rows, context, expected, actual, eagerOp, outputIndex)) {
            assertBitExact(context, expected, actual);
        }
    }

    /**
     * {@link #assertLaneMatchesNative(LaneUnderTest, List, String, INDArray, INDArray)} for rows that hold a
     * K-contraction whose lane declared a figure: {@code actual} is held to {@code declared * unit * M}, with
     * {@code magnitude} the contraction's {@code M} shaped like {@code expected} ({@link
     * MatmulContractionBound#magnitude}) and {@code k} its term count ({@link
     * MatmulContractionBound#contractionLength}), clamped to the worst-case envelope at that K. {@code magnitude}
     * may be {@code null} when the rows hold no contraction.
     */
    public static void assertLaneMatchesNative(LaneUnderTest lane, List<String> rows, String context,
                                               INDArray expected, INDArray actual, INDArray magnitude, long k) {
        if (assertContractionDeclared(lane.coverageEngineName, rows, context, expected, actual, magnitude, k)) return;
        if (!assertWithinDeclaredLaneBound(lane, rows, context, expected, actual)) {
            assertBitExact(context, expected, actual);
        }
    }

    /**
     * A vendor delegation helper's output against native's for a caller that holds the helper's {@code
     * vendorEngine} and the row it ran by name or alias (no {@link CatalogRow}, no operand to state a
     * contraction's magnitude from):
     * the row's declared bound on that vendor when one exists ({@code COVERAGE_DELEGATION_ULP}, read by
     * {@link #composedTranscendentalUlpBound(String, String, String)}, the native side's own
     * declared bound already applied), bit-exact ({@link
     * #assertBitExact}) when none does. A contraction row is bit-exact when the vendor's order and native's are both the framework's, and otherwise
     * held to the worst-case envelope at its own K.
     */
    public static void assertDelegationMatchesNative(String vendorEngine, String row, String context,
                                                     INDArray expected, INDArray actual) {
        assertDelegationMatchesNative(vendorEngine, row, context, expected, actual, null, 0L);
    }

    /**
     * {@link #assertDelegationMatchesNative(String, String, String, INDArray, INDArray)} for a caller that also holds
     * the call's {@code inputs}: the row's declared vendor edges ({@link #withDeclaredVendorEdges}) are set aside
     * first, and what remains is held to the row's own rule.
     */
    public static void assertDelegationMatchesNative(String vendorEngine, String row, String context,
                                                     INDArray[] inputs, INDArray expected, INDArray actual) {
        assertDelegationMatchesNative(vendorEngine, row, context, inputs, VendorEdgeContract.CallParams.NONE,
                expected, actual);
    }

    /**
     * {@link #assertDelegationMatchesNative(String, String, String, INDArray[], INDArray, INDArray)} for a call whose
     * declared vendor edges name its own parameters ({@code params}: a clamp's bounds, a leaky alpha;
     * {@link VendorEdgeContract#resolve}).
     */
    public static void assertDelegationMatchesNative(String vendorEngine, String row, String context,
                                                     INDArray[] inputs, VendorEdgeContract.CallParams params,
                                                     INDArray expected, INDArray actual) {
        assertDelegationMatchesNative(vendorEngine, row, context, expected,
                withDeclaredVendorEdges(vendorEngine, row, context, inputs, params, expected, actual, null));
    }

    /**
     * {@code actual} with every element a declared vendor edge of ({@code vendorEngine}, {@code row}) accepts replaced
     * by {@code expected}'s ({@link VendorEdgeContract}, read off the catalog's {@code COVERAGE_DELEGATION_EDGE}
     * lines), so the comparison that follows measures only what no fact declares. It is the rule the native helper
     * sweep applies (ReferenceLaneHarness.cpp's acceptDeclaredVendorEdges): an INPUT0 fact reads {@code inputs[0]}
     * and a gradient fact {@code inputs[1]}, each at the element's own C-order index and only when it is one-to-one
     * with the output; a NATIVE_OUTPUT fact reads the expected element; a ROW_MAX fact needs the line maximum only its
     * own comparator folds and is applied only by {@link #withDeclaredVendorEdges(String, String, String, INDArray[],
     * INDArray, INDArray, double[])}. Returns {@code actual} itself when no fact accepted an element; otherwise the
     * accepted elements are printed as {@code DECLARED_EDGE}, per fact, and a copy is returned.
     */
    public static INDArray withDeclaredVendorEdges(String vendorEngine, String row, String context, INDArray[] inputs,
                                                   INDArray expected, INDArray actual) {
        return withDeclaredVendorEdges(vendorEngine, row, context, inputs, expected, actual, null);
    }

    /**
     * {@link #withDeclaredVendorEdges(String, String, String, INDArray[], INDArray, INDArray)} for a comparator that
     * folds each output element's reduction line: {@code rowMax} holds the line's FLOAT32 maximum as the vendor folds
     * it, one per output element in C order (an attention row's, {@link OpenVinoSdpaFusionEdge#rowMax}), and a ROW_MAX
     * fact reads it. {@code null} means the caller folds no line, and a ROW_MAX fact is not applied.
     */
    public static INDArray withDeclaredVendorEdges(String vendorEngine, String row, String context, INDArray[] inputs,
                                                   INDArray expected, INDArray actual, double[] rowMax) {
        return withDeclaredVendorEdges(vendorEngine, row, context, inputs, VendorEdgeContract.CallParams.NONE,
                expected, actual, rowMax);
    }

    /**
     * {@link #withDeclaredVendorEdges(String, String, String, INDArray[], INDArray, INDArray, double[])} at the call's
     * own {@code params}: each declared fact is resolved there first ({@link VendorEdgeContract#resolve}), and one that
     * names a parameter the call does not carry is not applied. An INPUT1 fact reads {@code inputs[1]} under
     * right-aligned broadcasting to {@code expected}'s shape (a unit extent repeats), as the native sweep does.
     */
    public static INDArray withDeclaredVendorEdges(String vendorEngine, String row, String context, INDArray[] inputs,
                                                   VendorEdgeContract.CallParams params, INDArray expected,
                                                   INDArray actual, double[] rowMax) {
        return withDeclaredVendorEdges(vendorEngine, row, context, inputs, params, expected, actual, rowMax, null);
    }

    /**
     * {@link #withDeclaredVendorEdges(String, String, String, INDArray[], VendorEdgeContract.CallParams, INDArray,
     * INDArray, double[])} for a comparator that holds the value an unfused vendor activation read for each output
     * element ({@code preActivation}, C order: a matmul region's own result before its activation), which a
     * PRE_ACTIVATION fact reads. {@code null} means the caller holds none, and a PRE_ACTIVATION fact is not applied.
     */
    public static INDArray withDeclaredVendorEdges(String vendorEngine, String row, String context, INDArray[] inputs,
                                                   VendorEdgeContract.CallParams params, INDArray expected,
                                                   INDArray actual, double[] rowMax, double[] preActivation) {
        if (!expected.dataType().isFPType() || expected.dataType() != actual.dataType()
                || expected.length() != actual.length()) return actual;
        final KernelSpecContract contract = KernelSpecContract.contract(row);
        final String catalogRow = contract == null ? row : contract.getName();
        final List<VendorEdgeContract.Fact> declared =
                VendorEdgeContract.facts(vendorEngine, catalogRow, catalogInventory());
        if (declared.isEmpty()) return actual;
        final int n = (int) expected.length();
        if (rowMax != null && rowMax.length != n) {
            fail(context + ": " + rowMax.length + " folded line maxima for an output of " + n + " element(s)");
        }
        if (preActivation != null && preActivation.length != n) {
            fail(context + ": " + preActivation.length + " pre-activation values for an output of " + n
                    + " element(s)");
        }
        final double[] x = edgeOperand(inputs, 0, n);
        final double[] g = x == null ? null : edgeOperand(inputs, 1, n);
        final double[] second = broadcastEdgeOperand(inputs, 1, expected.shape());
        final List<VendorEdgeContract.Fact> usable = new ArrayList<>();
        for (VendorEdgeContract.Fact declaredFact : declared) {
            final VendorEdgeContract.Fact fact = VendorEdgeContract.resolve(declaredFact, params);
            if (fact == null) continue;
            if (fact.operand == VendorEdgeContract.Operand.ROW_MAX && rowMax == null) continue;
            if (fact.operand == VendorEdgeContract.Operand.PRE_ACTIVATION && preActivation == null) continue;
            if (fact.operand == VendorEdgeContract.Operand.INPUT0 && x == null) continue;
            if (fact.operand == VendorEdgeContract.Operand.INPUT1 && second == null) continue;
            if (fact.gradient && g == null) continue;
            usable.add(fact);
        }
        if (usable.isEmpty()) return actual;
        final double[] e = expected.dup('c').castTo(DataType.DOUBLE).data().asDouble();
        final double[] a = actual.dup('c').castTo(DataType.DOUBLE).data().asDouble();
        final INDArray accepted = actual.dup('c');
        final Map<String, Integer> perFact = new TreeMap<>();
        for (int i = 0; i < n; i++) {
            if (Double.doubleToRawLongBits(e[i]) == Double.doubleToRawLongBits(a[i])) continue;
            if (Double.isNaN(e[i]) && Double.isNaN(a[i])) continue;
            final VendorEdgeContract.Fact by = VendorEdgeContract.acceptedBy(usable, expected.dataType(),
                    x == null ? Double.NaN : x[i], second == null ? Double.NaN : second[i],
                    g == null ? Double.NaN : g[i], rowMax == null ? Double.NaN : rowMax[i],
                    preActivation == null ? Double.NaN : preActivation[i], e[i], a[i]);
            if (by == null) continue;
            accepted.putScalar(i, e[i]);
            perFact.merge(by.kind + "(" + by.source + ")", 1, Integer::sum);
        }
        if (perFact.isEmpty()) return actual;
        System.out.println("DECLARED_EDGE " + vendorEngine + " " + catalogRow + " " + context + ": " + perFact);
        return accepted;
    }

    /**
     * {@code inputs[k]} read at each C-order element of an output of {@code shape} under right-aligned broadcasting (a
     * unit extent repeats), as doubles: ReferenceLaneHarness.cpp's vendorEdgeBroadcastIndices. {@code null} when the
     * operand is absent, not a float operand, of higher rank, or has an extent that is neither 1 nor the output's.
     */
    static double[] broadcastEdgeOperand(INDArray[] inputs, int k, long[] shape) {
        if (inputs == null || inputs.length <= k || inputs[k] == null || !inputs[k].dataType().isFPType()) return null;
        final long[] own = inputs[k].shape();
        if (own.length > shape.length) return null;
        final long[] extent = new long[shape.length];
        Arrays.fill(extent, 1L);
        System.arraycopy(own, 0, extent, shape.length - own.length, own.length);
        for (int axis = 0; axis < shape.length; axis++) {
            if (extent[axis] != 1L && extent[axis] != shape[axis]) return null;
        }
        final double[] values = inputs[k].dup('c').castTo(DataType.DOUBLE).data().asDouble();
        long n = 1;
        for (long d : shape) n *= d;
        final double[] out = new double[(int) n];
        for (int i = 0; i < out.length; i++) {
            long rest = i;
            long index = 0;
            long stride = 1;
            for (int axis = shape.length - 1; axis >= 0; axis--) {
                final long coordinate = shape[axis] > 0 ? rest % shape[axis] : 0;
                rest = shape[axis] > 0 ? rest / shape[axis] : 0;
                if (extent[axis] != 1L) index += coordinate * stride;
                stride *= extent[axis];
            }
            out[i] = values[(int) index];
        }
        return out;
    }

    /** {@code inputs[k]} in C order as doubles when it is a float operand one-to-one with an {@code n}-element output. */
    private static double[] edgeOperand(INDArray[] inputs, int k, int n) {
        if (inputs == null || inputs.length <= k || inputs[k] == null || inputs[k].length() != n
                || !inputs[k].dataType().isFPType()) return null;
        return inputs[k].dup('c').castTo(DataType.DOUBLE).data().asDouble();
    }

    /**
     * {@link #assertDelegationMatchesNative(String, String, String, INDArray, INDArray)} for a contraction row
     * whose vendor declared a figure: {@code actual} is held to {@code declared * unit * M} ({@code magnitude}
     * shaped like {@code expected}, {@code k} the term count), clamped to the worst-case envelope at that K.
     */
    public static void assertDelegationMatchesNative(String vendorEngine, String row, String context,
                                                     INDArray expected, INDArray actual, INDArray magnitude,
                                                     long k) {
        if (firstContractionRow(List.of(row)) != null) {
            final String helper = helperEngineOf(vendorEngine, context);
            if (assertContractionDeclared(helper, List.of(row), context, expected, actual, magnitude, k)) return;
        } else {
            // An eager vendor that ran a FOLD row folded it in the library's own order (FoldUlpBounds.h: an eager
            // helper's fold order is VENDOR). A fold that owes native its bits falls through to the row's own rules
            // below; one held to the envelope needs the fold's magnitude, which only assertFoldMatchesNative is given.
            final String report = catalogInventory();
            final FoldUlp.Family family = FoldUlp.familyOfRow(row, report);
            if (family != null && ContractionUlp.hasDeclaredDtype(expected.dataType())) {
                final String helper = helperEngineOf(vendorEngine, context);
                if (!FoldUlp.oweBits(helper, family, expected.dataType(), report)) {
                    throw new AssertionError(context + ": row '" + row + "' is a " + family + " fold that '" + helper
                            + "' orders itself (" + FoldUlp.engineOrder(helper, report) + "), held to the envelope "
                            + "relative to the fold's magnitude M; compare it through assertFoldMatchesNative with "
                            + "the FoldMagnitude helper of " + family);
                }
            }
        }
        final KernelSpecContract contract = KernelSpecContract.contract(row);
        final String catalogRow = contract == null ? row : contract.getName();
        if (delegationUntested(vendorEngine, catalogRow, catalogInventory())) {
            // Delegated-untested (user ruling 2026-11-25): shape and dtype still hold; the distance is measured
            // and printed as evidence for the transcendental ADR, not held to a bound nobody has declared.
            assertArrayEquals(expected.shape(), actual.shape(), context + ": shape");
            assertEquals(expected.dataType(), actual.dataType(), context + ": dtype");
            final INDArray difference =
                    Transforms.abs(expected.castTo(DataType.DOUBLE).sub(actual.castTo(DataType.DOUBLE)));
            System.out.println("DELEGATED-UNTESTED " + vendorEngine + " " + catalogRow + " " + context
                    + ": no declared evaluator bound (user ruling 2026-11-25); max |native - vendor| = "
                    + difference.maxNumber().doubleValue());
            return;
        }
        final double declared = composedTranscendentalUlpBound(vendorEngine, catalogRow, catalogInventory());
        if (declared > 0.0) {
            assertArrayEquals(expected.shape(), actual.shape(), context + ": shape");
            assertEquals(expected.dataType(), actual.dataType(), context + ": dtype");
            assertNotSignificantBound(context, expected, actual, declared, 0.0, null);
        } else {
            assertBitExact(context, expected, actual);
        }
    }

    /**
     * The declared-bound comparison for a caller that holds {@code engine} (a lane's {@code
     * ENGINE_FMA_POLICY} name) and the rows of what it ran by name or alias, with no {@link CatalogRow}:
     * each row's own {@code CONTRACT_ROW_ULP} bound and {@code CONTRACT_ROW_VENDOR_ULP} share on {@code
     * engine}, summed as independent roundings of the one value (the rule {@link #assertOutputMatches}
     * states). A single row that IS its vendor-evaluated primitive ({@code LEAF}) with no composed share is
     * held to its bound on the output dtype's own ULP lattice by {@link TranscendentalUlp#assertWithin};
     * every other sum goes to {@link #assertNotSignificantBound}'s flat bound (no {@link CatalogRow}, so no
     * op to replay for a leaf envelope). False, with nothing compared, when no row declares a bound on the
     * engine: the caller's exact rule then stands.
     */
    public static boolean assertWithinDeclaredEngineBound(String engine, List<String> rows, String context,
                                                          INDArray expected, INDArray actual) {
        return assertWithinDeclaredEngineBound(engine, rows, context, expected, actual, null);
    }

    public static boolean assertWithinDeclaredEngineBound(String engine, List<String> rows, String context,
                                                          INDArray expected, INDArray actual,
                                                          Supplier<DynamicCustomOp> eagerOp) {
        return assertWithinDeclaredEngineBound(engine, rows, context, expected, actual, eagerOp, 0);
    }

    public static boolean assertWithinDeclaredEngineBound(String engine, List<String> rows, String context,
                                                          INDArray expected, INDArray actual,
                                                          Supplier<DynamicCustomOp> eagerOp, int outputIndex) {
        final String report = catalogInventory();
        double composed = 0.0;
        double vendor = 0.0;
        int vendorRows = 0;
        boolean vendorLeaf = true;
        for (String row : rows) {
            // CONTRACT_ROW_ULP and CONTRACT_ROW_VENDOR_ULP are keyed by the row's registered name; a caller
            // may hold an alias.
            KernelSpecContract contract = KernelSpecContract.contract(row);
            final String registered = contract == null ? row : contract.getName();
            composed += composedEngineUlpBound(engine, registered, report);
            final TranscendentalUlp.RowBound share =
                    TranscendentalUlp.rowBound(registered, engine, expected.dataType(), report);
            if (share != null) {
                vendor += share.ulp;
                vendorRows++;
                vendorLeaf &= share.leafShaped;
            }
        }
        if (composed + vendor <= 0.0) return false;
        if (composed == 0.0 && rows.size() == 1 && vendorRows == 1 && vendorLeaf) {
            TranscendentalUlp.assertWithin(context + " [" + engine + " vendor-evaluated transcendental]", expected,
                    actual, vendor, i -> "");
        } else {
            final String flatFailure = notSignificantFailure(context, expected, actual, composed + vendor, 0.0, null,
                    "native", i -> "");
            if (flatFailure != null) {
                final DynamicCustomOp op = eagerOp != null ? eagerOp.get() : null;
                final double[] leafAllowance =
                        op != null ? leafEnvelopeForOp(engine, op, expected, outputIndex, context) : null;
                if (leafAllowance == null) fail(flatFailure);
                final String envelopeFailure = notSignificantFailure(context, expected, actual, composed + vendor, 0.0,
                        leafAllowance, "native", i -> "");
                if (envelopeFailure != null) fail(envelopeFailure);
            }
        }
        return true;
    }

    /**
     * {@link #isNotSignificantFmaCell}'s flat FMA-rounding contribution to {@code c}'s declared ULP
     * bound: the narrow figure of the inventory's {@code NOT_SIGNIFICANT_ULP} line for a HALF/BFLOAT16
     * output, else its wide figure, when that cell is admitted, else {@code 0.0}. {@link
     * #assertOutputMatches} sums it with {@link #leafUlpBound}.
     */
    private static double fmaUlpBound(CatalogRow c, DataType dtype, String report) {
        if (!isNotSignificantFmaCell(c, report)) return 0.0;
        return fmaUlpBound(dtype, report);
    }

    /** The inventory's {@code NOT_SIGNIFICANT_ULP} figure for an admitted FMA cell of output {@code dtype}. */
    private static double fmaUlpBound(DataType dtype, String report) {
        final Matcher m = NOT_SIGNIFICANT_ULP.matcher(report);
        if (!m.find()) {
            fail("the catalog inventory carries no NOT_SIGNIFICANT_ULP line: the native library predates the "
                    + "declared FMA contraction bound (NumericsPermission.h)");
        }
        final boolean narrowStorage = dtype == DataType.HALF || dtype == DataType.BFLOAT16;
        return Double.parseDouble(narrowStorage ? m.group(2) : m.group(1));
    }

    /**
     * {@link #composedTranscendentalUlpBound}'s leaf-chain contribution to {@code c}'s declared ULP
     * bound: the native catalog report's {@code COVERAGE_DELEGATION_ULP} line for a {@link
     * DelegationCatalogRow}, its {@code CONTRACT_ROW_ULP} line for a row on a lane, {@code 0.0}
     * for neither or when the line is absent. {@code 0.0} here and from {@link #fmaUlpBound} keeps
     * {@link #assertOutputMatches} on {@link #assertRawBitExact} exactly as before either
     * mechanism existed.
     */
    private static double leafUlpBound(CatalogRow c, String report) {
        if (c instanceof DelegationCatalogRow) {
            return composedTranscendentalUlpBound(((DelegationCatalogRow) c).vendorEngine, c.build.row, report);
        }
        return c.lane != null ? composedTranscendentalUlpBound(c.lane, c.build.row, report) : 0.0;
    }

    /**
     * {@code c}'s share through a transcendental its lane evaluates with the target's own library
     * (ADR-0179; {@code TranscendentalUlpBounds.h}): the native catalog report's {@code
     * CONTRACT_ROW_VENDOR_ULP <row> <engine> <dtype> <bound> <LEAF|GLUE>} line, read by {@link
     * TranscendentalUlp#rowBound} and keyed like {@link #leafUlpBound}, the dtype being the output's.
     * {@code null} when the row has none -- the lane evaluates no transcendental of this row with its own
     * library, so the row keeps every other rule and is bit-exact when none applies -- and for a {@link
     * DelegationCatalogRow}, whose vendor facts are its {@code COVERAGE_DELEGATION_*} lines.
     */
    private static TranscendentalUlp.RowBound vendorRowBound(CatalogRow c, DataType dtype, String report) {
        if (c instanceof DelegationCatalogRow || c.lane == null) return null;
        return TranscendentalUlp.rowBound(c.build.row, c.lane.coverageEngineName, dtype, report);
    }

    /** {@code row}'s own {@code fmaSum=} field off the native catalog report's CONTRACT_ROW line
     *  (KernelSpec.cpp) -- the one row-level fact {@link #isNotSignificantFmaCell} and {@link
     *  #fmaUlpBound} both read, never two separate parses of the same line. */
    private static String fmaSumShape(String row, String report) {
        return contractField(row, sharedContractInventoryRow(report, row), "fmaSum");
    }

    /**
     * NumericsPermission.h's bounded-deviation comparison (ADR-0141 "Bounded-numerics
     * admission"): {@code |expected - actual|} within {@code declaredUlpBound} ULP at every element,
     * {@code declaredUlpBound} being the combined bound {@link #assertOutputMatches} computed for this cell.
     * Its shares are measured apart ({@link #notSignificantBound}): {@code fmaUlpBound}, a contraction's
     * rounding, in ULP of the larger of unit scale and {@code expected}'s own binade (a contraction's terms
     * are unit scale however small their sum is); the rest, a bound on {@code expected}'s own value, on the
     * dtype's lattice in every binade (exp(5.9) = 375 one FLOAT32 ULP from native is 3.05e-5 away; erfc(5) =
     * 1.5e-12 is held to its own 1.1e-19 ULP, never to the 6e-8 ULP of 1/2, which admits a 100% error).
     * {@link TranscendentalUlp#unitRoundoff} is the ULP on {@code [0.5, 1)}, the SAME per-dtype constant
     * {@link #assertContractionBound} uses ({@link MatmulContractionBound#unitRoundoff}).
     * Unlike {@link MatmulContractionBound#assertWithin}, every special-value class the policy
     * declares SIGNIFICANT stays an exact-match requirement regardless of the bound: NaN (both
     * sides or neither), +-Infinity (sign-exact), signed zero (sign-exact whenever either side is
     * zero -- a flat bound would otherwise silently admit a {@code 0.0}/{@code -0.0} mismatch).
     * A nonzero subnormal {@code expected} is held on the dtype's own lattice, as {@link TranscendentalUlp}
     * holds it, the ULP measure NumericsPermission.h states every threshold in, never the flat unit-scale
     * bound (whose absolute distance can be far wider than the whole subnormal range):
     * <ul>
     *   <li>an {@code actual} of +-0 FAILS whatever the bound: a flush to zero (the signed-zero clause,
     *       which compares bits and runs first);</li>
     *   <li>an {@code actual} of the other sign FAILS: the lattice distance across zero is small, the
     *       value is not;</li>
     *   <li>otherwise {@code actual} is at most {@code declaredUlpBound} representable steps away
     *       ({@link TranscendentalUlp#ulpDistance}); {@code declaredUlpBound} 0 is exact. A flush to the
     *       nearest normal is about 2^(mantissa bits) steps from all but the largest subnormals and fails;
     *       a composition whose declared normal-range error carries into an underflowing result lands a
     *       rounding step from native's, which the declared bound admits.</li>
     * </ul>
     *
     * <p>{@code leafAllowance}, when non-null, is the per-element reach of the declared leaf
     * tolerances ({@link #leafEnvelope}), already centred on {@code expected}. An element's bound
     * is then the larger of the flat binade bound above and {@code fmaUlpBound}'s own binade bound
     * plus that allowance: the flat bound takes every operation downstream of a leaf for unit gain,
     * which a sum that cancels is not, so the envelope can be wider and is never narrower.
     * {@code fmaUlpBound} is the flat FMA-rounding share of {@code declaredUlpBound}; the leaf
     * share is what the allowance replaces. The special-value classes are decided before either
     * bound is consulted. Package-private so {@link LeafEnvelopeBoundTest} can hold the comparison
     * to constructed lane outputs.
     */
    /**
     * Two runs of one native op that differ only in the fold order of a contraction nested inside it (native
     * attention's Q.K^T and P.V products go through MmulHelper, which hands them to oneDNN's batched matmul when
     * helpers are allowed): held to NumericsPermission.h's not-significant bound, read from the inventory's
     * {@code NOT_SIGNIFICANT_ULP} line (its narrow figure for a HALF/BFLOAT16 output, else its wide figure), never
     * restated here, with every special-value class exact ({@link #assertNotSignificantBound}).
     */
    public static void assertNotSignificant(String context, INDArray expected, INDArray actual) {
        final Matcher m = NOT_SIGNIFICANT_ULP.matcher(ContractionUlp.inventoryReport());
        if (!m.find()) {
            fail("the catalog inventory carries no NOT_SIGNIFICANT_ULP line: the native library predates the "
                    + "declared not-significant bound (NumericsPermission.h)");
        }
        final DataType dtype = expected.dataType();
        final boolean narrowStorage = dtype == DataType.HALF || dtype == DataType.BFLOAT16;
        // The whole bound is the nested contraction's fold order: a contraction share, held at unit scale.
        final double declared = Double.parseDouble(narrowStorage ? m.group(2) : m.group(1));
        assertNotSignificantBound(context, expected, actual, declared, declared, null);
    }

    static void assertNotSignificantBound(String context, INDArray expected, INDArray actual,
                                          double declaredUlpBound, double fmaUlpBound, double[] leafAllowance) {
        final String failure =
                notSignificantFailure(context, expected, actual, declaredUlpBound, fmaUlpBound, leafAllowance, "native",
                        i -> "");
        if (failure != null) fail(failure);
    }

    /**
     * {@link #assertNotSignificantBound}'s comparison: the failure message, or {@code null} when
     * every element is inside its bound.
     */
    private static String notSignificantFailure(String context, INDArray expected, INDArray actual,
                                                double declaredUlpBound, double fmaUlpBound,
                                                double[] leafAllowance, String expectedLabel,
                                                IntFunction<String> operands) {
        final DataType dtype = expected.dataType();
        // The bound and the subnormal lattice are the expected dtype's: an actual of another dtype is a mismatch
        // (TranscendentalUlp.compare's own check), never measured on a lattice that does not hold its values.
        if (actual.dataType() != dtype) {
            return context + ": dtype " + actual.dataType() + " differs from " + expectedLabel + "'s " + dtype;
        }
        final double unitBound = declaredUlpBound * MatmulContractionBound.unitRoundoff(dtype);
        final double minNormal = minNormalMagnitude(dtype);
        double[] e = expected.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        double[] a = actual.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        int n = e.length;
        if (leafAllowance != null && leafAllowance.length != n) {
            return context + ": the leaf envelope holds " + leafAllowance.length + " element(s), the output " + n;
        }
        int mismatches = 0;
        StringBuilder report = new StringBuilder();
        for (int i = 0; i < n; i++) {
            boolean agrees;
            boolean enveloped = false;
            double bound = unitBound;
            double flat = unitBound;
            double envelope = 0.0;
            final ElementParity parity = specialValueParity(e[i], a[i]);
            if (parity != ElementParity.FINITE) {
                agrees = parity == ElementParity.AGREE;
            } else if (e[i] == 0.0 || a[i] == 0.0) {
                agrees = Double.doubleToLongBits(e[i]) == Double.doubleToLongBits(a[i]);
            } else if (Math.abs(e[i]) < minNormal) {
                // The subnormal lattice's spacing (2 u minNormal: 2^-149 FLOAT, 2^-133 BFLOAT16, 2^-24 HALF,
                // 2^-1074 DOUBLE), stated so the report's |diff| and bound read in one unit.
                bound = declaredUlpBound * 2.0 * MatmulContractionBound.unitRoundoff(dtype) * minNormal;
                flat = bound;
                // +-0 against this nonzero expected already failed in the signed-zero clause above.
                agrees = Math.signum(e[i]) == Math.signum(a[i])
                        && (double) TranscendentalUlp.ulpDistance(e[i], a[i], dtype) <= declaredUlpBound;
            } else {
                // The contraction share at the larger of unit scale and expected's binade, every other share on
                // expected's own lattice (notSignificantBound).
                flat = notSignificantBound(dtype, e[i], fmaUlpBound, declaredUlpBound - fmaUlpBound);
                bound = flat;
                if (leafAllowance != null) {
                    enveloped = true;
                    envelope = notSignificantBound(dtype, e[i], fmaUlpBound, 0.0) + leafAllowance[i];
                    bound = Math.max(flat, envelope);
                }
                agrees = Math.abs(e[i] - a[i]) <= bound;
            }
            if (!agrees && mismatches++ < REPORTED_MISMATCHES) {
                report.append("\n  [").append(i).append("] ").append(expectedLabel).append('=').append(e[i])
                        .append(" compiled=").append(a[i])
                        .append(" |diff|=").append(Math.abs(e[i] - a[i])).append(" bound=").append(bound);
                if (enveloped) report.append(" flat=").append(flat).append(" envelope=").append(envelope);
                report.append(operands.apply(i));
            }
        }
        if (mismatches == 0) return null;
        return context + ": " + mismatches + "/" + n + " elements outside the declared not-significant bound "
                + "(exact on NaN/Infinity/signed-zero; a subnormal on its own lattice):" + report;
    }

    private static final String ENVELOPE_DECLINES = "ENVELOPE_DECLINES:";

    /**
     * True for a verdict of {@code NativeOps#evaluateOpLeafEnvelopeOnReferenceLane} that says the
     * envelope does not apply to the call: the envelope's own {@code ENVELOPE_DECLINES:<reason>},
     * or the reference lane having no central program for the row ({@code NO_PROGRAM}), declining
     * it ({@code REFERENCE_DECLINES:}) or not resolving the op ({@code REJECTED:}), the three
     * verdicts {@code KernelSpecLaneRowParityTest} reads as "the reference lane has no opinion".
     * Any other non-empty verdict is a reference-lane defect.
     */
    static boolean isLeafEnvelopeDecline(String verdict) {
        return verdict.startsWith(ENVELOPE_DECLINES) || verdict.startsWith("NO_PROGRAM")
                || verdict.startsWith("REFERENCE_DECLINES:") || verdict.startsWith("REJECTED:");
    }

    /**
     * Per-element room the declared leaf tolerances leave {@code c}'s result on output {@code
     * outputIndex}: the native leaf envelope ({@code NativeOps#evaluateOpLeafEnvelopeOnReferenceLane},
     * ADR-0141 "Row-level bound = the envelope the declared leaf tolerance implies") of the row
     * replayed on the reference lane with each declared-approximate leaf displaced inside its
     * tolerance -- the leaves {@code c.lane} composes for a lane row, every declared leaf for a
     * {@link DelegationCatalogRow}. Element {@code i} is the envelope there when the reference
     * lane's undisplaced value is {@code expected}'s own value and {@code 0.0} elsewhere, so the
     * envelope is never centred on a value that is not the oracle and the bound at such an element
     * stays the flat one. {@code null} when the envelope does not apply ({@link
     * #isLeafEnvelopeDecline}): the caller keeps the flat bound. Any other verdict is a
     * reference-lane defect and fails here, the stance {@code KernelSpecLaneRowParityTest}'s
     * reference oracle takes, never a fall back to the flat bound.
     */
    private static double[] leafEnvelope(CatalogRow c, INDArray[] inputs, INDArray expected, int outputIndex) {
        if (expected.length() == 0) return null;
        final String laneEngine = c instanceof DelegationCatalogRow ? null : c.lane.coverageEngineName;
        return leafEnvelopeForOp(laneEngine, buildEagerOp(c, inputs), expected, outputIndex, String.valueOf(c));
    }

    private static double[] leafEnvelopeForOp(String laneEngine, DynamicCustomOp op, INDArray expected,
                                              int outputIndex, String label) {
        final long length = expected.length();
        if (length == 0 || op == null) return null;
        // OpContext#close() declares `throws Exception`; close explicitly in a finally, as
        // KernelSpecLaneRowParityTest's reference-lane oracle does.
        OpContext context = KernelCatalogConstruction.eagerContextWithOutputs(op);
        try {
            try (DoublePointer envelope = new DoublePointer(length)) {
                final String verdict = Nd4j.getNativeOps().evaluateOpLeafEnvelopeOnReferenceLane(
                        null, op.opHash(), context.contextPointer(), laneEngine, outputIndex, envelope, length);
                if (isLeafEnvelopeDecline(verdict)) return null;
                if (!verdict.isEmpty()) {
                    fail(label + ": the leaf envelope failed with a verdict that is no decline (" + verdict
                            + ") -- the reference lane disagrees with itself (whole vs streamed), violated its "
                            + "contract or threw; this is a graph/reference/ defect to triage, never a reason to "
                            + "fall back to the flat bound.");
                }
                final double[] reference = context.getOutputArrays().get(outputIndex).castTo(DataType.DOUBLE)
                        .dup('c').data().asDouble();
                final double[] oracle = expected.castTo(DataType.DOUBLE).dup('c').data().asDouble();
                final double[] allowance = new double[(int) length];
                for (int i = 0; i < allowance.length; i++) {
                    allowance[i] = Double.compare(reference[i], oracle[i]) == 0 ? envelope.get(i) : 0.0;
                }
                return allowance;
            }
        } finally {
            try {
                context.close();
            } catch (Exception e) {
                throw new RuntimeException(label + ": failed to close the leaf-envelope OpContext", e);
            }
        }
    }

    /**
     * NumericsPermission.h's per-dtype normal/subnormal boundary magnitude, the lattice's own ({@link
     * TranscendentalUlp#minNormal}) for every floating dtype; zero for a non-floating dtype, which has no
     * subnormals.
     */
    private static double minNormalMagnitude(DataType dtype) {
        return TranscendentalUlp.isLatticeType(dtype) ? TranscendentalUlp.minNormal(dtype) : 0.0;
    }

    /**
     * The not-significant bound at one element whose {@code expected} is a finite normal of {@code dtype}: the sum of
     * the declared bound's two independent shares, each in its own measure. The one implementation of that measure:
     * {@link #notSignificantFailure}, {@link #printLeafEnvelopeAudit} and {@code LeafEnvelopeBoundTest} all call it.
     * <ul>
     *   <li>{@code contractionUlp}, a contraction's rounding: a product-fed sum a {@code VENDOR_DECIDES} lane may fuse
     *       ({@link #isNotSignificantFmaCell}, {@link #fmaUlpBound}) or a nested contraction's fold order ({@link
     *       #assertNotSignificant}). A contraction's terms are unit scale however small their sum is, so this share is
     *       held at the larger of unit scale and {@code expected}'s binade: below 1/2 one ULP is {@link
     *       TranscendentalUlp#unitRoundoff}.</li>
     *   <li>{@code elementUlp}, every other share: a declared-approximate leaf chain ({@link #leafUlpBound}), a
     *       vendor-evaluated transcendental's GLUE share ({@link #vendorRowBound}), a delegation's declared bound. It
     *       bounds {@code expected}'s own value, so it is held on the dtype's lattice in every binade ({@link
     *       TranscendentalUlp#spacing}), the measure NumericsPermission.h states it in and the one {@link
     *       TranscendentalUlp#assertWithin} already holds a LEAF row to: erfc(5) = 1.5e-12 is held to its own ULP
     *       (1.1e-19 in FLOAT32), never to the 6e-8 ULP of 1/2.</li>
     * </ul>
     * A non-floating {@code dtype} has no rounding to bound: zero, so the element compares exactly.
     */
    static double notSignificantBound(DataType dtype, double expected, double contractionUlp, double elementUlp) {
        if (!TranscendentalUlp.isLatticeType(dtype)) return 0.0;
        final double spacing = TranscendentalUlp.spacing(expected, dtype);
        return contractionUlp * Math.max(TranscendentalUlp.unitRoundoff(dtype), spacing) + elementUlp * spacing;
    }

    /**
     * A CONVOLUTION row is a K-contraction exactly as a MATMUL row is -- RowDispatch.h's own
     * central policy name ({@code kConvolutionAssociationPolicy =
     * "native_convolution_expansion_contract_and_col2im/1"}) declares it one, and {@link
     * MatmulContractionBound#boundFromMagnitude}'s javadoc already anticipates it ("a contraction
     * that is not one matmul call (a convolution's im2col GEMM, chained depthwise/pointwise
     * GEMMs)"). ONEDNN_GRAPH's conv2d/conv3dnew/deconv2d/deconv3d/depthwise_conv2d (forward and
     * their _bp gradients) mismatch native (helpers off: libnd4j's own im2col+GEMM/col2im, not
     * oneDNN) by a few FLOAT32 ULPs -- oneDNN's own internal GEMM summing the receptive field in a
     * different, equally valid order, exactly the reassociation {@link MatmulContractionBound}
     * exists to tolerate for MATMUL rows; {@link #assertRawBitExact} held CONVOLUTION rows to raw
     * bit equality instead because no CONVOLUTION branch existed here at all.
     *
     * <p>{@code magnitude} (the gamma_K bound's {@code |alpha| sum|x||w|} term) is computed by
     * running this row's OWN native op, unmodified (same iArgs/bArgs, helpers off, so it is the
     * same im2col+GEMM/col2im expansion the central policy names), on every operand's
     * absolute value -- correct because every CONVOLUTION expansion here (forward conv/deconv and
     * their input/weight gradients) is a sum of products with no sign-dependent branch, so
     * abs-then-contract equals sum of absolute products exactly, regardless of which of the row's
     * (possibly several) native outputs this harness compares ({@code outputIndex}).
     *
     * <p>{@code k}, the per-element term count the gamma_K rounding term scales with, uses
     * operand 1's (the row's weight/kernel operand) element count. For a forward conv/deconv this
     * is exact (kernel volume * output channels, depthwise's own per-channel kernel volume still
     * safely over-counts by the input-channel factor); for a weight-gradient output it is only a
     * conservative stand-in, not the true batch*spatial term count -- {@link
     * MatmulContractionBound#boundFromMagnitude}'s gamma term grows with {@code k}, so a smaller
     * true count only makes this bound more generous, never unsound, regardless of which output
     * index {@code outputIndex} names (output 0's input gradient, or a later gradW/gradB whose
     * true term count this value only conservatively stands in for).
     */
    private static void assertConvolutionContractionBound(CatalogRow c, String context, INDArray[] inputs,
                                                            INDArray expected, INDArray actual, int outputIndex,
                                                            ExpectedSide side) {
        // buildEagerOp -- never a hand-rolled DynamicCustomOp.builder(opName).addInputs(...) -- so the
        // magnitude/finite-magnitude probes are constructed exactly the way the real nativeOp/helperOp
        // was (same tArgs/iArgs/bArgs/sArgs recipe on top of the shared inputs/outputIndex). A
        // hand-rolled rebuild that only re-added iArgs/bArgs silently dropped any other structural
        // operand the real construction added, letting the probe's calculateOutputShape diverge from
        // the real op's for a later multi-output row (every conv*_bp's gradW/gradB) -- exactly why
        // expected.reshape(bound.shape()) below used to throw instead of comparing anything.
        INDArray[][] probeInputs = absAndFiniteInputs(inputs);
        DynamicCustomOp magnitudeOp = buildEagerOp(c, probeInputs[0]);
        DynamicCustomOp finiteMagnitudeOp = buildEagerOp(c, probeInputs[1]);
        long k = inputs.length > 1 ? inputs[1].length() : 1;
        // ADR-0184 decision 5: a contraction owes native its bits only when the engine under test and native both
        // fold in the framework's own order (contractionOwesBits, read off registrations); otherwise the worst-case
        // envelope.
        final boolean owesBits = contractionOwesBits(c, expected.dataType());
        runConvolutionContractionBound(owesBits, magnitudeOp, finiteMagnitudeOp, k, c.dtype, context, expected,
                actual, outputIndex, side);
    }

    /**
     * The native-vs-compiled CONVOLUTION contraction bound (see the {@code CatalogRow}-taking
     * overload's javadoc for the full derivation), over plain op facts instead of {@code
     * CatalogRow}/{@code iArgValuesFor} machinery -- the reuse seam {@link ConvGemmLaneParityTest}
     * calls, so the bound math stays in exactly ONE place for every CONVOLUTION-category caller.
     *
     * @param outputIndex which of this row's own outputs {@code expected}/{@code actual} came
     *                    from. The magnitude probe re-runs this SAME row and must read that same
     *                    index back, never a hardcoded 0: a multi-output row (every {@code
     *                    conv*_bp}/{@code deconv*_bp}/{@code depthwise_conv2d_bp}) has outputs of
     *                    different shapes (gradI vs. gradW/gradB), so probing output 0 while the
     *                    caller compares a later output reshapes {@code expected} to the wrong
     *                    element count and throws instead of comparing anything.
     */
    public static void assertConvolutionContractionBound(String opName, long[] iArgs, boolean[] bArgs,
                                                           DataType dtype, String context, INDArray[] inputs,
                                                           INDArray expected, INDArray actual, int outputIndex) {
        // Every numeric operand is abs-ed: an integer VALUE operand (conv3dnew's INT32 input,
        // ADR-0127 mixed storage) enters the magnitude sum like a float one, and a literal-int
        // structural operand (conv2d_input_bp's gradIShape, KernelSpecOpTable.cpp's withLiteralInt)
        // holds non-negative extents, so abs leaves it unchanged.
        INDArray[][] probeInputs = absAndFiniteInputs(inputs);
        DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder(opName)
                .addInputs(probeInputs[0]);
        DynamicCustomOp.DynamicCustomOpsBuilder finiteBuilder = DynamicCustomOp.builder(opName)
                .addInputs(probeInputs[1]);
        if (iArgs.length > 0) {
            builder.addIntegerArguments(iArgs);
            finiteBuilder.addIntegerArguments(iArgs);
        }
        if (bArgs.length > 0) {
            builder.addBooleanArguments(bArgs);
            finiteBuilder.addBooleanArguments(bArgs);
        }
        long k = inputs.length > 1 ? inputs[1].length() : 1;
        // No engine under test is named here: the worst-case envelope alone (the lane-keyed form is the CatalogRow
        // overload above, which reads the engine from the row).
        runConvolutionContractionBound(false, builder.build(), finiteBuilder.build(), k, dtype, context, expected,
                actual, outputIndex, ExpectedSide.NATIVE);
    }

    /**
     * {@link #assertConvolutionContractionBound(String, long[], boolean[], DataType, String, INDArray[],
     * INDArray, INDArray, int)} for the engine named as the lane under test (ADR-0184 decision 5). The engine's contraction order is read off its registration (ContractionUlp.engineOrder): bit-exact when it and native both fold in the framework's own order, otherwise held to the worst-case envelope at the call's own K. An engine that declares nothing FAILS naming the missing entry — the
     * envelope alone is the ceiling, never a lane's tolerance.
     */
    public static void assertEngineConvolutionContractionBound(String engine, String opName, long[] iArgs,
                                                                 boolean[] bArgs, DataType dtype, String context,
                                                                 INDArray[] inputs, INDArray expected, INDArray actual,
                                                                 int outputIndex) {
        // An integer contraction (every value operand integer: the integer-join schedule, or the u8/i8 x i8 quantized
        // contract's int32 accumulator, QuantizedConvolutionContract.h) sums exactly in every fold order and reaches
        // its output through one conversion, so the lane owes native its bits. The inventory declares no order for it
        // (ContractionUlpBounds.h contractionOutputTypes()): there is no rounding to bound.
        if (integerContraction(inputs)) {
            assertBitExact(context + " [" + engine + " integer contraction, exact in every order]", expected, actual);
            return;
        }
        final String report = ContractionUlp.inventoryReport();
        final ContractionUlp.Order order = ContractionUlp.engineOrder(engine, report);
        // Native's GEMM order is stated per OUTPUT type (KernelSpecConsistency.cpp's NATIVE_CONTRACTION_ORDER lines),
        // never per operand storage.
        final boolean owesBits = ContractionUlp.oweBits(order, ContractionUlp.nativeOrder(expected.dataType(), report));
        INDArray[][] probeInputs = absAndFiniteInputs(inputs);
        DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder(opName)
                .addInputs(probeInputs[0]);
        DynamicCustomOp.DynamicCustomOpsBuilder finiteBuilder = DynamicCustomOp.builder(opName)
                .addInputs(probeInputs[1]);
        if (iArgs.length > 0) {
            builder.addIntegerArguments(iArgs);
            finiteBuilder.addIntegerArguments(iArgs);
        }
        if (bArgs.length > 0) {
            builder.addBooleanArguments(bArgs);
            finiteBuilder.addBooleanArguments(bArgs);
        }
        long k = inputs.length > 1 ? inputs[1].length() : 1;
        runConvolutionContractionBound(owesBits, builder.build(), finiteBuilder.build(), k, dtype,
                context + " [" + engine + " " + order + " order"
                        + "]",
                expected, actual, outputIndex, ExpectedSide.NATIVE);
    }

    /** Whether the convolution's two value operands (data, weights) are both integer: an exact integer contraction. */
    private static boolean integerContraction(INDArray[] inputs) {
        return inputs.length > 1 && inputs[0] != null && inputs[1] != null
                && inputs[0].dataType().isIntType() && inputs[1].dataType().isIntType();
    }

    /**
     * {@link #assertEngineConvolutionContractionBound(String, String, long[], boolean[], DataType, String,
     * INDArray[], INDArray, INDArray, int)} for the lane under test: the engine is the lane's own
     * {@code coverageEngineName}.
     */
    public static void assertEngineConvolutionContractionBound(LaneUnderTest lane, String opName, long[] iArgs,
                                                                 boolean[] bArgs, DataType dtype, String context,
                                                                 INDArray[] inputs, INDArray expected, INDArray actual,
                                                                 int outputIndex) {
        assertEngineConvolutionContractionBound(lane.coverageEngineName, opName, iArgs, bArgs, dtype, context,
                inputs, expected, actual, outputIndex);
    }

    /** Every numeric operand of {@code inputs}, split into its absolute value (index 0) and its
     *  FINITE-terms-only absolute value (index 1, {@link #finiteMasked}) -- the per-element
     *  FINITE-terms-only magnitude sum (ADR-0141 case (3), mirroring {@code
     *  MatmulContractionBound#overflowMask} for the GEMM bound). Both {@code
     *  assertConvolutionContractionBound} overloads share this one construction instead of
     *  duplicating it. */
    private static INDArray[][] absAndFiniteInputs(INDArray[] inputs) {
        INDArray[] absInputs = new INDArray[inputs.length];
        INDArray[] finiteAbsInputs = new INDArray[inputs.length];
        for (int i = 0; i < inputs.length; i++) {
            boolean numeric = inputs[i].dataType().isNumerical();
            INDArray operand = numeric ? magnitudeOperand(inputs[i]) : inputs[i];
            absInputs[i] = numeric ? Transforms.abs(operand, true) : operand;
            finiteAbsInputs[i] = numeric ? finiteMasked(operand) : operand;
        }
        return new INDArray[][]{absInputs, finiteAbsInputs};
    }

    /** The operand a magnitude probe takes the absolute value of. An integer operand holding a
     *  negative value enters as DOUBLE: the magnitude of a signed type's minimum is not a value of
     *  that type ({@code abs(Integer.MIN_VALUE)} is {@code Integer.MIN_VALUE}), so an absolute
     *  value taken in the operand's own storage leaves that element negative and the probe then
     *  sums a negative "magnitude" into a negative bound. The convolution reads an integer value
     *  operand through a widening conversion either way, so the DOUBLE operand is the same sum of
     *  products. An integer operand with no negative element keeps its type and its values (its
     *  absolute value is itself): a literal extent operand ({@code conv2d_input_bp}'s gradIShape)
     *  has to stay the integer shape vector the op reads. */
    private static INDArray magnitudeOperand(INDArray operand) {
        boolean negativeInteger = operand.dataType().isIntType() && !operand.isEmpty()
                && operand.minNumber().doubleValue() < 0;
        return negativeInteger ? operand.castTo(DataType.DOUBLE) : operand;
    }

    /** Shared exec+bound+assert tail for both {@code assertConvolutionContractionBound} overloads
     *  above: runs the already-constructed magnitude/finite-magnitude probe ops (helpers off), builds
     *  the ADR-0141 bound from output {@code outputIndex}, and asserts {@code expected}/{@code actual}
     *  (that SAME output index) are within it. */
    private static void runConvolutionContractionBound(boolean owesBits, DynamicCustomOp magnitudeOp,
                                                         DynamicCustomOp finiteMagnitudeOp, long k, DataType dtype,
                                                         String context, INDArray expected, INDArray actual,
                                                         int outputIndex, ExpectedSide side) {
        final boolean previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        INDArray magnitude, finiteMagnitude;
        try {
            Nd4j.getEnvironment().allowHelpers(false);
            magnitude = Nd4j.exec(magnitudeOp)[outputIndex];
            finiteMagnitude = Nd4j.exec(finiteMagnitudeOp)[outputIndex];
        } finally {
            Nd4j.getEnvironment().allowHelpers(previousHelpers);
        }
        if (owesBits) {
            assertBitExact(context + " (conv, k<=" + k + ")", expected, actual);
            return;
        }
        MatmulContractionBound.Tolerance tolerance = MatmulContractionBound.toleranceFromMagnitude(magnitude,
                finiteMagnitude, k, MatmulContractionBound.unitRoundoff(dtype));
        long[] shape = tolerance.bound().shape();
        assertWithin(context + " (conv, k<=" + k + ")", expected.reshape(shape), actual.reshape(shape), tolerance,
                side);
    }

    /** Every NaN/Infinite element of a floating {@code arr} replaced by 0, then absolute value --
     *  the FINITE-terms-only counterpart of a straight {@code abs(arr)}, used to probe whether a
     *  CONVOLUTION row's finite terms alone (excluding any literal non-finite operand) can
     *  overflow the accumulator (ADR-0141 case (3); see {@link #assertConvolutionContractionBound}). */
    private static INDArray finiteMasked(INDArray arr) {
        return MatmulContractionBound.finiteAbs(arr).castTo(arr.dataType());
    }

    /** One element's verdict under the parity oracle's special-value rule ({@link #specialValueParity}). */
    public enum ElementParity {
        /** Two NaNs, whatever their payloads and signs, or the same infinity: the pair agrees. */
        AGREE,
        /** A NaN against a value that is not NaN (either way), or an infinity against anything but the same infinity. */
        DIFFER,
        /** Two finite values: the caller's own measure decides (native's bits, the declared ULP, a bound). */
        FINITE
    }

    /**
     * The parity oracle: the one special-value rule every parity comparison of a computed float result applies before
     * its finite measure (ADR-0154, 2026-11-28 addendum, the user's ruling that any quiet NaN equals any quiet NaN).
     * <ul>
     *   <li>A NaN against a NaN AGREEs: neither payload nor sign is compared, at FLOAT8, FLOAT8_E5M2, HALF, BFLOAT16,
     *       FLOAT32 and DOUBLE alike. A VALUE_COMPUTE op (arithmetic, unary/binary/ternary maths, neg/abs, a fused
     *       chain, a Max/Min/AMax/AMin/NormMax value) promises that a NaN propagates, never which NaN.</li>
     *   <li>A NaN against a value that is not NaN DIFFERs, either way: propagation stays strict.</li>
     *   <li>An infinity AGREEs only with the same infinity: its sign stays strict.</li>
     *   <li>Two finite values are FINITE: the caller holds them to its own measure.</li>
     * </ul>
     * Not this rule's: an index (ArgMax/ArgMin's first-NaN index compares as an integer) and a BITWISE_EXACT or raw
     * storage copy, whose words compare as words. Values are taken widened to DOUBLE, which every float storage
     * converts to exactly on every finite value and infinity, and to a NaN on every NaN.
     */
    public static ElementParity specialValueParity(double expected, double actual) {
        final boolean expectedNaN = Double.isNaN(expected);
        final boolean actualNaN = Double.isNaN(actual);
        if (expectedNaN || actualNaN) return expectedNaN && actualNaN ? ElementParity.AGREE : ElementParity.DIFFER;
        if (Double.isInfinite(expected) || Double.isInfinite(actual)) {
            return expected == actual ? ElementParity.AGREE : ElementParity.DIFFER;
        }
        return ElementParity.FINITE;
    }

    /**
     * The parity oracle on stored words, for a witness that reads its outputs as words (BitCast) so that a finite
     * element's exact bits are compared. Equal words agree. Otherwise two words agree only when both are NaNs of
     * {@code dtype}, whatever their payload and sign ({@link #specialValueParity}). Every other pair differs: ±0, two
     * infinities, a NaN against a value, two different finite values. An integer or BOOL {@code dtype} has no NaN, so
     * its words agree only when they are equal. A BITWISE_EXACT result or a raw storage copy compares its words with
     * {@code ==}, never through this.
     */
    public static boolean storageWordsAgree(DataType dtype, long expected, long actual) {
        if (expected == actual) return true;
        if (!dtype.isFPType()) return false;
        return specialValueParity(storageWordValue(dtype, expected), storageWordValue(dtype, actual))
                == ElementParity.AGREE;
    }

    /**
     * Every element's stored word of a float array, in C order, as the low bits of a long. Each is read through the
     * BitCast op into the equal-width integer carrier (DOUBLE to LONG, FLOAT to INT32, HALF / BFLOAT16 to UINT16,
     * FLOAT8 / FLOAT8_E5M2 to UINT8), never through a float conversion or a buffer's byte serialization, either of
     * which can rewrite a NaN.
     */
    public static long[] storageWords(INDArray array) {
        final DataType dtype = array.dataType();
        final DataType carrier;
        switch (dtype) {
            case DOUBLE: carrier = DataType.LONG; break;
            case FLOAT: carrier = DataType.INT32; break;
            case HALF:
            case BFLOAT16: carrier = DataType.UINT16; break;
            case FLOAT8:
            case FLOAT8_E5M2: carrier = DataType.UINT8; break;
            default: throw new IllegalArgumentException("storageWords: " + dtype + " is not a float storage type");
        }
        final int n = (int) array.length();
        final long[] words = new long[n];
        if (n == 0) return words;
        final INDArray bits = Nd4j.create(carrier, n);
        Nd4j.exec(new BitCast(array.dup('c').reshape(n), carrier, bits));
        for (int i = 0; i < n; i++) words[i] = bits.getLong(i);
        return words;
    }

    /**
     * The exact value of one float storage word of {@code dtype}, widened to DOUBLE: every finite word and infinity is
     * exact and every NaN word is a NaN. Only the low bits of {@code word} that the storage holds are read. FLOAT8 is
     * E4M3FN, which has no infinity and only one NaN code, S.1111.111. FLOAT8_E5M2, HALF, BFLOAT16, FLOAT and DOUBLE
     * are IEEE-shaped.
     */
    public static double storageWordValue(DataType dtype, long word) {
        switch (dtype) {
            case DOUBLE:
                return Double.longBitsToDouble(word);
            case FLOAT:
                return Float.intBitsToFloat((int) word);
            case BFLOAT16:
                return Float.intBitsToFloat(((int) word & 0xffff) << 16);
            case HALF:
                return ieeeStorageWord((int) word & 0xffff, 5, 10);
            case FLOAT8_E5M2:
                return ieeeStorageWord((int) word & 0xff, 5, 2);
            case FLOAT8:
                if (((int) word & 0x7f) == 0x7f) return Double.NaN;
                return finiteStorageWord((int) word & 0xff, 4, 3);
            default:
                throw new IllegalArgumentException("storageWordValue: " + dtype + " is not a float storage type");
        }
    }

    private static double ieeeStorageWord(int word, int exponentBits, int mantissaBits) {
        final int exponentMask = (1 << exponentBits) - 1;
        if (((word >>> mantissaBits) & exponentMask) == exponentMask) {
            if ((word & ((1 << mantissaBits) - 1)) != 0) return Double.NaN;
            return ((word >>> (exponentBits + mantissaBits)) & 1) != 0
                    ? Double.NEGATIVE_INFINITY : Double.POSITIVE_INFINITY;
        }
        return finiteStorageWord(word, exponentBits, mantissaBits);
    }

    private static double finiteStorageWord(int word, int exponentBits, int mantissaBits) {
        final int bias = (1 << (exponentBits - 1)) - 1;
        final int exponent = (word >>> mantissaBits) & ((1 << exponentBits) - 1);
        final int mantissa = word & ((1 << mantissaBits) - 1);
        final double magnitude = exponent == 0
                ? Math.scalb((double) mantissa, 1 - bias - mantissaBits)
                : Math.scalb((double) (mantissa | (1 << mantissaBits)), exponent - bias - mantissaBits);
        return ((word >>> (exponentBits + mantissaBits)) & 1) != 0 ? -magnitude : magnitude;
    }

    /**
     * The one bit-exact output comparison every lane and delegation parity test holds a result to when no
     * declared special case applies (ADR-0184, decision 5): shape and dtype agree, then every element passes the
     * parity oracle ({@link #specialValueParity}: any NaN equals any NaN, an infinity only the same infinity) and every
     * finite element has native's own bits, so a signed zero differs from its opposite. Integral and BOOL storage
     * compares by value. There is no epsilon: {@code INDArray#equals} carries one, so a parity test never calls it.
     */
    public static void assertBitExact(String context, INDArray expected, INDArray actual) {
        assertArrayEquals(expected.shape(), actual.shape(), context + ": shape");
        assertEquals(expected.dataType(), actual.dataType(), context + ": dtype");
        assertRawBitExact(context, expected, actual, "native", "compiled", i -> "");
    }

    private static void assertRawBitExact(String context, INDArray expected, INDArray actual,
                                          String expectedLabel, String actualLabel, IntFunction<String> operands) {
        int n = (int) expected.length();
        int mismatches = 0;
        StringBuilder report = new StringBuilder();

        // Branch on the OUTPUT arrays' own actual dtype (expected.dataType(), already asserted
        // == actual.dataType() by assertOutputMatches above), not c.dtype. c.dtype is the test
        // case's INPUT dtype label; for a mixed-input-dtype row (reduce_variance/reduce_stdev's
        // summaryStatsMixedInputSignature / reduceMomentsMixedInputSignature, KernelSpecOpTable.cpp
        // / KernelSpecPilots.cpp) it is INT/LONG/BOOL while the op's real output is always a FLOAT
        // type -- DataTypeUtils::pickFloatingType(X) for a non-real X returns
        // Environment::defaultFloatDataType() unconditionally (LegacyStatsOp.cpp::
        // calculateOutputShape, reduceVariance.cpp/reduceStDev.cpp's own DECLARE_TYPES: input ANY,
        // output ALL_FLOATS). Branching on c.dtype sent a genuinely FLOAT32/DOUBLE result through
        // the "else" (integral) branch below, which calls plain numeric .asLong() instead of a
        // bit-exact float/double comparison -- for 32-bit-wide float storage that produced
        // "reduce_stdev/INT" mismatch reports showing a float32 bit pattern's int32 reinterpretation
        // (e.g. native=1234658944 is 0x49976680 = 1240272.0f) one float32 ULP away from compiled's
        // 1234659072 (0x49976700 = 1240288.0f) -- a false-positive artifact of the wrong comparison
        // path, not a real production difference. Every non-mixed-input row still has
        // expected.dataType() == c.dtype by construction (SAME_AS_INPUT is the default), so this is
        // a no-op for every row besides the mixed-input ones it fixes.
        final DataType compareDtype = expected.dataType();
        if (compareDtype == DataType.DOUBLE) {
            double[] e = expected.dup('c').data().asDouble();
            double[] a = actual.dup('c').data().asDouble();
            for (int i = 0; i < n; i++) {
                final ElementParity parity = specialValueParity(e[i], a[i]);
                final boolean agrees = parity == ElementParity.FINITE
                        ? Double.doubleToRawLongBits(e[i]) == Double.doubleToRawLongBits(a[i])
                        : parity == ElementParity.AGREE;
                if (!agrees) {
                    if (mismatches++ < REPORTED_MISMATCHES) {
                        report.append("\n  [").append(i).append("] ").append(expectedLabel).append('=')
                                .append(e[i]).append(" (0x")
                                .append(Long.toHexString(Double.doubleToRawLongBits(e[i])))
                                .append(") ").append(actualLabel).append('=').append(a[i]).append(" (0x")
                                .append(Long.toHexString(Double.doubleToRawLongBits(a[i]))).append(')')
                                .append(operands.apply(i));
                    }
                }
            }
        } else if (isFloatingDtype(compareDtype)) {
            // HALF/BFLOAT16/FLOAT8/FLOAT8_E5M2: widen to FLOAT32 first. The widen is exact on every finite value and
            // infinity, so a finite element's widened bits are its storage value's; a NaN is the oracle's, whatever
            // its word (specialValueParity).
            float[] e = expected.castTo(DataType.FLOAT).dup('c').data().asFloat();
            float[] a = actual.castTo(DataType.FLOAT).dup('c').data().asFloat();
            for (int i = 0; i < n; i++) {
                final ElementParity parity = specialValueParity(e[i], a[i]);
                final boolean agrees = parity == ElementParity.FINITE
                        ? Float.floatToRawIntBits(e[i]) == Float.floatToRawIntBits(a[i])
                        : parity == ElementParity.AGREE;
                if (!agrees) {
                    if (mismatches++ < REPORTED_MISMATCHES) {
                        report.append("\n  [").append(i).append("] ").append(expectedLabel).append('=')
                                .append(e[i]).append(" (0x")
                                .append(Integer.toHexString(Float.floatToRawIntBits(e[i])))
                                .append(") ").append(actualLabel).append('=').append(a[i]).append(" (0x")
                                .append(Integer.toHexString(Float.floatToRawIntBits(a[i]))).append(')')
                                .append(operands.apply(i));
                    }
                }
            }
        } else {
            // Integral/BOOL storage: there is no rounding concept -- equal values already are
            // equal bits.
            long[] e = expected.dup('c').data().asLong();
            long[] a = actual.dup('c').data().asLong();
            for (int i = 0; i < n; i++) {
                if (e[i] != a[i]) {
                    if (mismatches++ < REPORTED_MISMATCHES) {
                        report.append("\n  [").append(i).append("] ").append(expectedLabel).append('=').append(e[i])
                                .append(' ').append(actualLabel).append('=').append(a[i]).append(operands.apply(i));
                    }
                }
            }
        }

        if (mismatches > 0) {
            fail(context + ": " + actualLabel + " output is not bit-exact with " + expectedLabel + " in " + mismatches + "/" + n
                    + " elements:" + report);
        }
    }

    /**
     * The bound of {@code moe_expert_ffn} (llm_compat_ops.cpp:185-256; its RowGraph kMoeExpertFfnGraph): with
     * operands (x [T, H], W [E, H, D], r [T, K], idx [T, K]),
     * <pre>
     *   gate[t, e] = sum_k r[t, k] * 1[idx[t, k] == e],   xg[t, e, h] = R(gate[t, e] * x[t, h]),
     *   out[t, d]  = R(sum_{e, h} xg[t, e, h] * W[e, h, d])        (tensormmul, iArgs 2,1,2,2,0,1)
     * </pre>
     * Native's own comparator for the cell is ReferenceLaneHarness.cpp's contractionVerdict: every node of the graph
     * is in rowGraphNodeIsLinear's set, so the row is a vendor-ordered contraction held to contractionCeilingUlp at
     * contractionTermBound's K (the largest operand's element count) times M, the row re-run in DOUBLE over the
     * absolute values of its operands. This is that comparison: the same M, the same K, and boundFromMagnitude's
     * {@code (2 gamma_K + 4u) M}, the envelope contractionCeilingUlp states (ContractionUlpBounds.h).
     *
     * <p>The envelope covers the two sides' tensormmul folds; it holds as the whole difference because both sides
     * reach the contraction with the same operands, bit for bit. onehot is exact, and so is each {@code r * 1} or
     * {@code r * 0} (a signed zero, or NaN for a non-finite r, in every order). A gate that sums at most two non-zero
     * terms is one correctly rounded addition, commutative and the same whether it accumulates in the storage type or
     * in one at least 2p + 1 bits wide (HALF and BFLOAT16 in FLOAT32). {@code xg} is one correctly rounded product on
     * both sides when the lane's multiply owes native its bits (the composite-node rule of {@link
     * #laneElementwiseOwesBits}). A call outside that (three non-zero gate terms, or a multiply that does not owe its
     * bits) has no derived bound and fails loudly here. Where the contraction itself owes native its bits (both folds
     * FRAMEWORK: native's HALF/BFLOAT16 usualGemm beside a framework-ordered lane) the cell is raw-bit.
     *
     * <p>The index operand selects experts and is no term of a product, so the magnitude run takes it unchanged:
     * its absolute value would select other experts.
     */
    private static void assertMoeExpertFfnBound(CatalogRow c, String context, INDArray[] inputs, INDArray expected,
                                                INDArray actual, int outputIndex, boolean owesBits,
                                                ExpectedSide side) {
        if (inputs.length != 4 || outputIndex != 0) {
            throw new IllegalStateException(context + ": moe_expert_ffn has operands (input, expertWeights, "
                    + "routingWeights, expertIndices) and one output; got " + inputs.length + " operands, output "
                    + outputIndex);
        }
        final String report = catalogInventory();
        if (!laneElementwiseOwesBits(c.lane, "multiply", c.dtype, report)) {
            throw new IllegalStateException(context + ": moe_expert_ffn has no derived bound on this lane: its gate "
                    + "products (the multiply nodes) do not owe native their bits, so the contraction's operands "
                    + "already differ");
        }
        final long experts = inputs[1].size(0);
        final long tokens = inputs[3].size(0);
        final long topK = inputs[3].size(1);
        final long[] indices = inputs[3].castTo(DataType.LONG).dup('c').data().asLong();
        final double[] routing = inputs[2].castTo(DataType.DOUBLE).dup('c').data().asDouble();
        for (long t = 0; t < tokens; t++) {
            for (long e = 0; e < experts; e++) {
                int nonZeroTerms = 0;
                for (long k = 0; k < topK; k++) {
                    final int at = (int) (t * topK + k);
                    final double term = indices[at] == e ? routing[at] : routing[at] * 0.0;
                    if (term != 0.0 || Double.isNaN(term)) nonZeroTerms++;
                }
                if (nonZeroTerms > 2) {
                    throw new IllegalStateException(context + ": moe_expert_ffn has no derived bound for this call: "
                            + "gate[" + t + ", " + e + "] sums " + nonZeroTerms + " non-zero terms, whose fold "
                            + "order is not the contraction's");
                }
            }
        }
        if (owesBits) {
            assertBitExact(context + " (moe_expert_ffn: the contraction and its operands owe native their bits)",
                    expected, actual);
            return;
        }
        final INDArray[] absolute = new INDArray[4];
        final INDArray[] finite = new INDArray[4];
        for (int i = 0; i < 3; i++) {
            absolute[i] = Transforms.abs(inputs[i].castTo(DataType.DOUBLE), true);
            finite[i] = MatmulContractionBound.finiteAbs(inputs[i]);
        }
        absolute[3] = inputs[3];
        finite[3] = inputs[3];
        long k = 1;
        for (INDArray input : inputs) k = Math.max(k, input.length());
        final boolean previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        INDArray magnitude;
        INDArray finiteMagnitude;
        try {
            Nd4j.getEnvironment().allowHelpers(false);
            magnitude = Nd4j.exec(buildEagerOp(c, absolute))[0];
            finiteMagnitude = Nd4j.exec(buildEagerOp(c, finite))[0];
        } finally {
            Nd4j.getEnvironment().allowHelpers(previousHelpers);
        }
        MatmulContractionBound.Tolerance tolerance = MatmulContractionBound.toleranceFromMagnitude(magnitude,
                finiteMagnitude, k, MatmulContractionBound.unitRoundoff(c.dtype));
        assertWithin(context + " (moe_expert_ffn, K<=" + k + ")", expected, actual, tolerance, side);
    }

    /**
     * A floating storage narrower than DOUBLE (FLOAT, HALF, BFLOAT16, FLOAT8, FLOAT8_E5M2), each exact in FLOAT32. The
     * FP8 types once fell to the integral branch of {@link #assertRawBitExact}, which compared their {@code asLong()}
     * integers rather than their values, so two different fractional FP8 results could compare equal.
     */
    private static boolean isFloatingDtype(DataType dtype) {
        return dtype.isFPType() && dtype != DataType.DOUBLE;
    }

    /**
     * ADR-0141's CONTRACT bound ({@link MatmulContractionBound}) at this dtype's own unit roundoff.
     * {@code alpha} is read from a scalar literally named {@code "alpha"} in this row's own declared
     * defaults when present (never guessed), else {@code 1.0}. A third operand (if supplied) is the
     * additive bias term -- except on a {@code FUSED_GEMM_SWIGLU} row without an RMS norm, whose
     * third operand is the up projection's {@code [K, N]} weight (biasInput == -1), a second GEMM
     * operand held to {@link MatmulContractionBound#swigluBound}.
     */
    private static void assertContractionBound(CatalogRow c, String context, INDArray[] inputs, INDArray expected,
                                                 INDArray actual, int outputIndex, ExpectedSide side) {
        // ADR-0184 decision 5: a contraction owes native its bits only when the engine under test and native both fold in
        // the framework's own order (contractionOwesBits, read off registrations). Otherwise it is held to the worst-case
        // envelope at its own K. The chained composites (gradient rows, PEFT chains, swiglu, rms_norm_linear) keep their
        // own derived envelope.
        final boolean owesBits = contractionOwesBits(c, expected.dataType());
        MatmulContractionBound.Tolerance composed = composedGradientTolerance(c, inputs, outputIndex);
        if (composed != null) {
            assertWithin(context + " (composed gradient, output " + outputIndex + ")", expected, actual, composed,
                    side);
            return;
        }
        INDArray[] peft = peftBounds(c, inputs);
        if (peft != null && outputIndex < peft.length) {
            // The forward rows chain two to four FLOAT32 GEMMs (an integer operand is converted to
            // FLOAT32 first, ADR-0131), so a stage's finite terms can overflow the accumulator and the
            // summation order alone decides which of +inf / -inf / NaN / a bounded value each element
            // lands on: ADR-0141's case (3), which every other contraction branch above applies.
            INDArray finiteMagnitude = outputIndex == 0 ? peftForwardFiniteMagnitude(c, inputs) : null;
            if (finiteMagnitude != null) {
                assertWithin(context + " (composite PEFT bound, output " + outputIndex + ")",
                        expected, actual, MatmulContractionBound.toleranceOf(peft[outputIndex], finiteMagnitude,
                                MatmulContractionBound.unitRoundoff(c.dtype)), side);
            } else {
                assertWithin(context + " (composite PEFT bound, output " + outputIndex + ")",
                        expected, actual, peft[outputIndex], side);
            }
            return;
        }
        if ("fused_gemm_swiglu_bp".equals(c.build.row)) {
            // (x, wGate, wUp, gradOut) -> (dX, dWGate, dWUp): the recompute GEMMs, the swish_mul_bp derivative
            // node and three gradient GEMMs (RowGraph.cpp:3160-3226). Its exp runs in the swish_mul_bp node, so the
            // lane's declared share is that node's when the row itself declares less.
            if (inputs.length != 4) {
                throw new IllegalStateException(context + ": fused_gemm_swiglu_bp expects operands (x, wGate, wUp, "
                        + "gradOut); got " + inputs.length + " operands");
            }
            // INC-6a8e4357f777: one cell, one verdict. owesBits is the shared contraction classification for all five
            // GEMMs (llm_ops.cpp:1001-1002, :1012, :1015, :1020, :1022), each dtype x dtype -> dtype through MmulHelper
            // on the row's one dtype (RowGraph.cpp:3170-3181). When every GEMM and the swish_mul_bp node owe native
            // their bits, every stage reads bit-identical inputs and the cell is raw-bit.
            final String report = catalogInventory();
            if (owesBits && laneElementwiseOwesBits(c.lane, "swish_mul_bp", c.dtype, report)) {
                assertBitExact(context + " (fused_gemm_swiglu_bp, output " + outputIndex
                        + ": every contraction and the derivative node owe native their bits)", expected, actual);
                return;
            }
            double expUlp = Math.max(MatmulContractionBound.vendorExpUlp(c.lane, c.build.row, c.dtype),
                    MatmulContractionBound.vendorExpUlp(c.lane, "swish_mul_bp", c.dtype));
            INDArray[] bounds = MatmulContractionBound.swigluBackwardBounds(inputs[0], inputs[1], inputs[2],
                    inputs[3], owesBits, MatmulContractionBound.unitRoundoff(c.dtype), expUlp);
            if (outputIndex >= bounds.length) {
                throw new IllegalStateException(context + ": fused_gemm_swiglu_bp has outputs (dX, dWGate, dWUp); "
                        + "no output " + outputIndex);
            }
            INDArray bound = bounds[outputIndex];
            // ADR-0141 case (3), as every other contraction branch applies it: where a stage's finite terms can
            // overflow the accumulator, the vendor GEMM's own fold decides between +-inf, NaN and a bounded value.
            INDArray finiteMagnitude = MatmulContractionBound.swigluBackwardFiniteMagnitudes(inputs[0], inputs[1],
                    inputs[2], inputs[3], MatmulContractionBound.unitRoundoff(c.dtype))[outputIndex];
            assertWithin(context + " (fused_gemm_swiglu_bp, output " + outputIndex + ")",
                    expected.reshape('c', bound.shape()), actual.reshape('c', bound.shape()),
                    MatmulContractionBound.toleranceOf(bound, finiteMagnitude,
                            MatmulContractionBound.unitRoundoff(c.dtype)), side);
            return;
        }
        if ("moe_expert_ffn".equals(c.build.row)) {
            assertMoeExpertFfnBound(c, context, inputs, expected, actual, outputIndex, owesBits, side);
            return;
        }
        // A composite row's outputs are not one product of operands 0 and 1 (RowGraph of row calls):
        // every branch below assumes a GEMM pair, so a composite row with no derived bound must fail
        // loudly instead of being bounded as matmul(inputs[0], inputs[1]).
        if (c.matmul != null && c.matmul.composite) {
            throw new IllegalStateException(context + ": composite MATMUL row " + c.build.row
                    + " has no derived bound for output " + outputIndex
                    + "; its outputs are not one product of operands 0 and 1");
        }
        if (c.matmul != null && "FUSED_GEMM_SWIGLU".equals(c.matmul.expansion) && c.matmul.rmsNormContractions == 0) {
            if (inputs.length != 3 || c.matmul.biasInput != -1) {
                throw new IllegalStateException(context + ": FUSED_GEMM_SWIGLU row expects operands (x, wGate, wUp)"
                        + " and no bias operand; got " + inputs.length + " operands, biasInput=" + c.matmul.biasInput);
            }
            double u = MatmulContractionBound.unitRoundoff(c.dtype);
            INDArray bound = MatmulContractionBound.swigluBound(inputs[0], inputs[1], inputs[2], u,
                    MatmulContractionBound.vendorExpUlp(c.lane, c.build.row, c.dtype));
            // ADR-0141 case (3), as every contraction branch applies it.
            assertWithin(context + " (K=" + K + ", swiglu)", expected, actual, MatmulContractionBound.toleranceOf(bound,
                    MatmulContractionBound.swigluFiniteMagnitude(inputs[0], inputs[1], inputs[2], u), u), side);
            return;
        }
        if (c.matmul != null && "FUSED_GEMM_SWIGLU".equals(c.matmul.expansion) && c.matmul.rmsNormContractions != 0) {
            // fused_rms_norm_swiglu (KernelSpecOpTable.cpp): operands are (x, gamma, wGate, wUp) --
            // falling through to the plain-GEMM default below would bound matmul(inputs[0],
            // inputs[1]) = matmul(x [M,K], gamma [K]) instead of the real swiglu(RMS(x)*wGate,
            // RMS(x)*wUp) [M,N] shape, which is exactly the "bound element count: expected N*M,
            // was M" mismatch this branch fixes.
            if (inputs.length != 4) {
                throw new IllegalStateException(context + ": fused_rms_norm_swiglu row expects operands "
                        + "(x, gamma, wGate, wUp); got " + inputs.length + " operands");
            }
            double epsilon = scalarDefault(c.scalars, "epsilon", (double) 1e-6f);
            double u = MatmulContractionBound.unitRoundoff(c.dtype);
            INDArray bound = MatmulContractionBound.fusedRmsNormSwigluBound(inputs[0], inputs[1], inputs[2],
                    inputs[3], epsilon, u, MatmulContractionBound.vendorExpUlp(c.lane, c.build.row, c.dtype));
            // ADR-0141 case (3), including the rms_norm sum-of-squares stage.
            INDArray finiteMagnitude = MatmulContractionBound.fusedRmsNormSwigluFiniteMagnitude(inputs[0], inputs[1],
                    inputs[2], inputs[3], epsilon, u);
            assertWithin(context + " (K=" + inputs[0].size(inputs[0].rank() - 1)
                            + ", fused_rms_norm_swiglu)", expected.reshape(bound.shape()),
                    actual.reshape(bound.shape()), MatmulContractionBound.toleranceOf(bound, finiteMagnitude, u), side);
            return;
        }
        if (c.matmul != null && "RMS_NORM_LINEAR".equals(c.matmul.expansion)) {
            // (x, gamma, w): the contraction's left operand is x's RMS normalization scaled by gamma.
            double epsilon = scalarDefault(c.scalars, "epsilon", (double) 1e-6f);
            double u = MatmulContractionBound.unitRoundoff(c.dtype);
            INDArray bound = MatmulContractionBound.rmsNormLinearBound(inputs[0], inputs[1], inputs[2], epsilon, u);
            // ADR-0141 case (3), including the rms_norm sum-of-squares stage.
            INDArray finiteMagnitude = MatmulContractionBound.rmsNormLinearFiniteMagnitude(inputs[0], inputs[1],
                    inputs[2], epsilon);
            assertWithin(context + " (K=" + inputs[0].size(inputs[0].rank() - 1)
                    + ", rms_norm_linear)", expected.reshape(bound.shape()), actual.reshape(bound.shape()),
                    MatmulContractionBound.toleranceOf(bound, finiteMagnitude, u), side);
            return;
        }
        double alpha = scalarDefault(c.scalars, "alpha", 1.0);
        if (c.matmul != null && c.matmul.backwardPair) {
            // (x, y, eps) at the row's own transpose IArgs (MatmulContract.h's MatmulBackwardProgram). The bound is the
            // contraction of the output being compared:
            //   output 0, dL/dx = alpha * op(eps) * op(y)^T, transposed when x was (part 0);
            //   output 1, dL/dy = alpha * op(x)^T * op(eps), transposed when y was (part 1).
            // Bounding dL/dx for output 1 compares arrays of different shapes.
            if (inputs.length != 3) {
                throw new IllegalStateException(context + ": a backward-pair row expects operands (x, y, eps); got "
                        + inputs.length);
            }
            if (outputIndex != 0 && outputIndex != 1) {
                throw new IllegalStateException(context + ": a backward-pair row has outputs dL/dx (0) and dL/dy (1); "
                        + "got output " + outputIndex);
            }
            long[] iArgs = iArgValuesFor(c);
            boolean transX = iArgs.length > 0 && iArgs[0] != 0;
            boolean transY = iArgs.length > 1 && iArgs[1] != 0;
            boolean transZ = iArgs.length > 2 && iArgs[2] != 0;
            String part = outputIndex == 0 ? " (backward pair, dL/dx)" : " (backward pair, dL/dy)";
            if (owesBits) {
                assertBitExact(context + part, expected, actual);
                return;
            }
            double u = MatmulContractionBound.unitRoundoff(c.dtype);
            MatmulContractionBound.Tolerance tolerance = outputIndex == 0
                    ? MatmulContractionBound.tolerance(inputs[2], inputs[1], transZ, !transY, transX, alpha, u)
                    : MatmulContractionBound.tolerance(inputs[0], inputs[2], !transX, transZ, transY, alpha, u);
            assertWithin(context + part, expected, actual, tolerance, side);
            return;
        }
        if (c.matmul != null && c.matmul.operandLists) {
            // MatmulArgSpec::operandLists (batched_gemm): operands are [alpha, beta, A_0..A_{p-1},
            // B_0..B_{p-1}] (matmulOperandListPairs(numInputs) == (numInputs - 2) / 2 pairs), not
            // the plain two-GEMM-operand convention the default branch below assumes -- inputs[0]/
            // inputs[1] are the alpha/beta scalars, not GEMM operands, which is why that default
            // branch degenerates to matmul(alpha, beta) (a 1-element result) instead of A_0 @ B_0.
            // This harness only ever builds one pair (BuildRow.numInputs fixes the row's total
            // operand count, KernelSpecOpTable.cpp), so the real GEMM pair is always inputs[2]/[3].
            if (inputs.length < 4 || (inputs.length - 2) % 2 != 0) {
                throw new IllegalStateException(context + ": operand-list row built with " + inputs.length
                        + " operands, which is not [alpha, beta, A..., B...]");
            }
            int pairs = (inputs.length - 2) / 2;
            if (pairs != 1) {
                throw new IllegalStateException(context + ": operand-list row built with " + inputs.length
                        + " operands (" + pairs + " pairs); this harness only constructs the single-pair case");
            }
            double operandListAlpha = inputs[0].getDouble(0);
            if (owesBits) {
                assertBitExact(context + " (K=" + inputs[2].size(inputs[2].rank() - 1)
                        + ", operand-list)", expected, actual);
                return;
            }
            MatmulContractionBound.Tolerance tolerance =
                    MatmulContractionBound.tolerance(inputs[2], inputs[3], false, false, false, operandListAlpha,
                            MatmulContractionBound.unitRoundoff(c.dtype));
            assertWithin(context + " (K=" + inputs[2].size(inputs[2].rank() - 1)
                    + ", operand-list)", expected, actual, tolerance, side);
            return;
        }
        // Only the row's declared bias operand is an additive term; any other operand past the two
        // GEMM operands is not added to the result.
        INDArray[] addends = c.matmul != null && c.matmul.biasInput >= 0 && c.matmul.biasInput < inputs.length
                ? new INDArray[]{inputs[c.matmul.biasInput]} : new INDArray[0];
        contractionBound(owesBits, c.dtype, context, inputs[0], inputs[1], alpha, expected, actual, addends, side);
    }

    /**
     * The default MATMUL CONTRACT bound (see the {@code CatalogRow}-taking overload's javadoc) over
     * plain operand facts -- untransposed {@code x @ y}, scaled by {@code alpha}, plus each of
     * {@code addends} -- instead of {@code CatalogRow}/catalog-scalar machinery: the reuse seam
     * {@link KernelPrimitiveValueTest} calls for its own hand-built plain-GEMM rows (no bias, alpha
     * 1, never backward-pair or operand-list), the same pattern {@link
     * #assertConvolutionContractionBound(String, long[], boolean[], DataType, String, INDArray[],
     * INDArray, INDArray, int)} already follows for CONVOLUTION, so the bound math and the
     * plain-GEMM operand convention stay in exactly ONE place for every caller.
     */
    public static void assertContractionBound(DataType dtype, String context, INDArray x, INDArray y, double alpha,
                                                INDArray expected, INDArray actual, INDArray... addends) {
        contractionBound(false, dtype, context, x, y, alpha, expected, actual, addends, ExpectedSide.NATIVE);
    }

    /**
     * {@link #assertContractionBound(DataType, String, INDArray, INDArray, double, INDArray, INDArray,
     * INDArray...)} for the lane {@code lane} (ADR-0184 decision 5): {@code actual} is held to the contraction ULP
     * the lane's engine declares at {@code dtype} ({@link ContractionUlp#require}, ContractionUlpBounds.h), clamped
     * to the worst-case envelope at this call's own K, never to the envelope alone. A lane that declares nothing
     * FAILS naming the missing declaration.
     */
    public static void assertContractionBound(LaneUnderTest lane, DataType dtype, String context, INDArray x,
                                                INDArray y, double alpha, INDArray expected, INDArray actual,
                                                INDArray... addends) {
        assertEngineContractionBound(lane.coverageEngineName, dtype, context, x, y, alpha, expected, actual,
                addends);
    }

    /**
     * {@link #assertContractionBound(LaneUnderTest, DataType, String, INDArray, INDArray, double, INDArray,
     * INDArray, INDArray...)} for any engine of the contraction table by name: a lane's engine name, or a vendor
     * helper's canonical {@code samediff::Engine} name ({@code onednn}, {@code cuda}, {@code arm}, ...).
     */
    public static void assertEngineContractionBound(String engine, DataType dtype, String context, INDArray x,
                                                      INDArray y, double alpha, INDArray expected, INDArray actual,
                                                      INDArray... addends) {
        final String report = ContractionUlp.inventoryReport();
        final ContractionUlp.Order order = ContractionUlp.engineOrder(engine, report);
        final boolean owesBits = ContractionUlp.oweBits(order, ContractionUlp.nativeOrder(dtype, report));
        contractionBound(owesBits, dtype, context + " [" + engine + " " + order + " order]", x, y, alpha, expected,
                actual, addends, ExpectedSide.NATIVE);
    }

    /** {@link #assertContractionBound(DataType, String, INDArray, INDArray, double, INDArray, INDArray,
     *  INDArray...)}, with {@code side} naming what {@code expected} is in the failure text. {@code owesBits}: the
     *  engine under test and native both fold in the framework's own order, so the result is compared bit for bit;
     *  otherwise the worst-case envelope. */
    private static void contractionBound(boolean owesBits, DataType dtype, String context,
                                         INDArray x, INDArray y, double alpha, INDArray expected, INDArray actual,
                                         INDArray[] addends, ExpectedSide side) {
        // ADR-0141 case (3): an edge-catalog operand (a literal +-Infinity/NaN, or a magnitude near
        // the storage dtype's own max) can make the K-contraction's FINITE terms alone overflow the
        // accumulator on reassociation -- a vendor GEMM's own blocking/order can then land on
        // +inf/-inf/NaN where native's sequential order lands on a different one of those (or vice
        // versa), with no "wrong" side. The tolerance's overflow mask flags exactly those elements;
        // every other element keeps assertWithin's unweakened exact-NaN/Inf-match-or-bound rule, so
        // a lane that drops a real NaN/infinity it was never entitled to drop still fails here.
        if (owesBits) {
            assertBitExact(context + " (K=" + x.size(x.rank() - 1) + ")", expected, actual);
            return;
        }
        MatmulContractionBound.Tolerance tolerance = MatmulContractionBound.tolerance(x, y, false, false, false, alpha,
                MatmulContractionBound.unitRoundoff(dtype), addends);
        assertWithin(context + " (K=" + x.size(x.rank() - 1) + ")", expected, actual, tolerance, side);
    }

    /** {@link MatmulContractionBound#assertWithin} under a contraction {@link
     *  MatmulContractionBound.Tolerance}, labelling {@code expected} by {@code side}. */
    private static void assertWithin(String context, INDArray expected, INDArray actual,
                                     MatmulContractionBound.Tolerance tolerance, ExpectedSide side) {
        MatmulContractionBound.assertWithin(context, expected, actual, tolerance.bound(), tolerance.overflowMask(),
                side.label(), side.nativeSuffix(expected));
    }

    /** {@link MatmulContractionBound#assertWithin} under a plain element bound, labelling {@code
     *  expected} by {@code side}. */
    private static void assertWithin(String context, INDArray expected, INDArray actual, INDArray bound,
                                     ExpectedSide side) {
        MatmulContractionBound.assertWithin(context, expected, actual, bound, null, side.label(),
                side.nativeSuffix(expected));
    }

    /**
     * Per-output CONTRACT tolerance of the composed MATMUL gradient rows whose outputs are not one
     * product of operands 0 and 1; null for every other row (the default branch then applies).
     * xw_plus_b_bp (xw_plus_b.cpp): (x, w, b, gradO) -> dLdx = gradO @ w^T, dLdw = x^T @ gradO,
     * dLdb = sum_0(gradO). matmul_bp_bp (RowGraph.cpp kMatmulBpBpGraph): (x, y, eps, gDx, gDy) ->
     * dX = matmul(gDy, eps, tY, !tZ, !tX), dY = matmul(eps, gDx, !tZ, tX, !tY), dEps =
     * matmul(gDx, y, tX, tY, tZ) + matmul(x, gDy, tX, tY, tZ), each scaled by alpha. Every output is
     * a contraction (or a sum of two), so each carries ADR-0141's case (3) like the plain product.
     */
    private static MatmulContractionBound.Tolerance composedGradientTolerance(CatalogRow c, INDArray[] inputs,
                                                                               int outputIndex) {
        double u = MatmulContractionBound.unitRoundoff(c.dtype);
        if ("xw_plus_b_bp".equals(c.build.row)) {
            INDArray x = inputs[0], w = inputs[1], g = inputs[3];
            switch (outputIndex) {
                case 0: return MatmulContractionBound.tolerance(g, w, false, true, false, 1.0, u);
                case 1: return MatmulContractionBound.tolerance(x, g, true, false, false, 1.0, u);
                case 2: return MatmulContractionBound.toleranceFromMagnitude(
                        Transforms.abs(g.castTo(DataType.DOUBLE), true).sum(0),
                        MatmulContractionBound.finiteAbs(g).sum(0), g.size(0), u);
                default: return null;
            }
        }
        if ("matmul_bp_bp".equals(c.build.row)) {
            double alpha = scalarDefault(c.scalars, "alpha", 1.0);
            long[] ia = iArgValuesFor(c);
            boolean tX = ia.length > 0 && ia[0] != 0, tY = ia.length > 1 && ia[1] != 0, tZ = ia.length > 2 && ia[2] != 0;
            switch (outputIndex) {
                case 0: return MatmulContractionBound.tolerance(inputs[4], inputs[2], tY, !tZ, !tX, alpha, u);
                case 1: return MatmulContractionBound.tolerance(inputs[2], inputs[3], !tZ, tX, !tY, alpha, u);
                case 2: {
                    INDArray other = Nd4j.matmul(inputs[0].castTo(DataType.DOUBLE), inputs[4].castTo(DataType.DOUBLE),
                            tX, tY, tZ).muli(alpha);
                    return MatmulContractionBound.tolerance(inputs[3], inputs[1], tX, tY, tZ, alpha, u, other)
                            .plus(MatmulContractionBound.tolerance(inputs[0], inputs[4], tX, tY, tZ, alpha, u));
                }
                default: return null;
            }
        }
        if ("batched_gemm_bp".equals(c.build.row)) {
            if (inputs.length < 5 || (inputs.length - 2) % 3 != 0) {
                throw new IllegalStateException("batched_gemm_bp: expected [alpha, beta, A..., B..., dLdC...], got "
                        + inputs.length + " operands");
            }
            int batchSize = (inputs.length - 2) / 3;
            long[] ia = iArgValuesFor(c);
            boolean tA = ia.length > 0 && ia[0] != 0;
            boolean tB = ia.length > 1 && ia[1] != 0;
            if (outputIndex == 0) {
                // dLdAlpha = sum_e sum((op(A_e) @ op(B_e)) * dLdC_e) in A_0's type, then assigned to alpha's type
                // (batched_gemm.cpp:275-305, RowGraph.cpp:6147-6167).
                double uMat = MatmulContractionBound.unitRoundoff(inputs[2].dataType());
                double uAlphaAcc = Math.max(uMat, u);
                double[] entryMag = new double[batchSize];
                double[] entryErr = new double[batchSize];
                double[] entryFin = new double[batchSize];
                double[] entryMaxFin = new double[batchSize];
                long totalTerms = 0L;
                long maxEntryTerms = 0L;
                for (int e = 0; e < batchSize; e++) {
                    INDArray a = inputs[2 + e];
                    INDArray b = inputs[2 + batchSize + e];
                    INDArray dLdC = inputs[2 + 2 * batchSize + e];
                    INDArray prodMag = MatmulContractionBound.magnitude(a, b, tA, tB, false, 1.0);
                    INDArray prodErr = MatmulContractionBound.bound(a, b, tA, tB, false, 1.0, uMat);
                    INDArray prodFin = MatmulContractionBound.magnitude(
                            MatmulContractionBound.finiteAbs(a), MatmulContractionBound.finiteAbs(b),
                            tA, tB, false, 1.0);
                    INDArray absC = Transforms.abs(dLdC.castTo(DataType.DOUBLE), true);
                    INDArray finC = MatmulContractionBound.finiteAbs(dLdC);
                    entryMag[e] = prodMag.mul(absC).sumNumber().doubleValue();
                    entryErr[e] = prodErr.mul(absC).sumNumber().doubleValue();
                    entryFin[e] = prodFin.mul(finC).sumNumber().doubleValue();
                    entryMaxFin[e] = prodFin.maxNumber().doubleValue();
                    long m = tA ? a.size(1) : a.size(0);
                    long n = tB ? b.size(0) : b.size(1);
                    long mn = m * n;
                    totalTerms += mn;
                    maxEntryTerms = Math.max(maxEntryTerms, mn);
                }
                if (inputs[0].length() <= 1) {
                    double sumMag = 0.0;
                    double sumErr = 0.0;
                    double sumFin = 0.0;
                    double maxFinProd = 0.0;
                    for (int e = 0; e < batchSize; e++) {
                        sumMag += entryMag[e];
                        sumErr += entryErr[e];
                        sumFin += entryFin[e];
                        maxFinProd = Math.max(maxFinProd, entryMaxFin[e]);
                    }
                    INDArray sumMagArr = Nd4j.zeros(DataType.DOUBLE, inputs[0].shape()).assign(sumMag);
                    INDArray sumErrArr = Nd4j.zeros(DataType.DOUBLE, inputs[0].shape()).assign(sumErr);
                    INDArray sumFinArr = Nd4j.zeros(DataType.DOUBLE, inputs[0].shape()).assign(sumFin);
                    INDArray maxFinArr = Nd4j.zeros(DataType.DOUBLE, inputs[0].shape()).assign(maxFinProd);
                    return MatmulContractionBound.toleranceOf(sumErrArr, maxFinArr, uAlphaAcc)
                            .plus(MatmulContractionBound.toleranceFromMagnitude(
                                    sumMagArr, sumFinArr, totalTerms, uAlphaAcc));
                }
                INDArray magArr = Nd4j.createFromArray(entryMag).reshape(inputs[0].shape());
                INDArray errArr = Nd4j.createFromArray(entryErr).reshape(inputs[0].shape());
                INDArray finArr = Nd4j.createFromArray(entryFin).reshape(inputs[0].shape());
                INDArray maxFinArr = Nd4j.createFromArray(entryMaxFin).reshape(inputs[0].shape());
                return MatmulContractionBound.toleranceOf(errArr, maxFinArr, uAlphaAcc)
                        .plus(MatmulContractionBound.toleranceFromMagnitude(
                                magArr, finArr, maxEntryTerms, uAlphaAcc));
            }
            if (outputIndex == 1) {
                INDArray zero = Nd4j.zeros(DataType.DOUBLE, inputs[1].shape());
                return MatmulContractionBound.toleranceOf(zero, zero, u);
            }
            if (outputIndex >= 2 && outputIndex < 2 + batchSize) {
                int e = outputIndex - 2;
                double alpha = inputs[0].length() > 1 ? inputs[0].getDouble(e) : inputs[0].getDouble(0);
                INDArray b = inputs[2 + batchSize + e];
                INDArray dLdC = inputs[2 + 2 * batchSize + e];
                return tA
                        ? MatmulContractionBound.tolerance(b, dLdC, tB, true, false, alpha, u)
                        : MatmulContractionBound.tolerance(dLdC, b, false, !tB, false, alpha, u);
            }
            if (outputIndex >= 2 + batchSize && outputIndex < 2 + 2 * batchSize) {
                int e = outputIndex - 2 - batchSize;
                double alpha = inputs[0].length() > 1 ? inputs[0].getDouble(e) : inputs[0].getDouble(0);
                INDArray a = inputs[2 + e];
                INDArray dLdC = inputs[2 + 2 * batchSize + e];
                return tB
                        ? MatmulContractionBound.tolerance(dLdC, a, true, tA, false, alpha, u)
                        : MatmulContractionBound.tolerance(a, dLdC, !tA, false, false, alpha, u);
            }
            return null;
        }
        return null;
    }

    /** dora_matmul.cpp:52 / :174: {@code eps = T_ARG(2)} when three tArgs are supplied, else 1e-8. */
    private static final double DORA_DEFAULT_EPS = 1e-8;

    /**
     * Per-output derived bounds ({@link PeftMatmulBound}, the same math {@link PeftMatmulLaneParityTest}
     * holds each row to) of the PEFT composite rows lora/loha/lokr/dora/multi_lora_matmul and their
     * _bp rows, indexed by the row's own output index; null for every other row, and for a PEFT row
     * whose arguments select a variant {@link PeftMatmulBound} has no derived bound for.
     *
     * <p>Arguments are read exactly the way {@code KernelCatalogReference#buildGenericGraph} supplies
     * them to the op: tArgs are {@code tArgDefaultsFor(c)} (the row's scalar defaults, else its sample
     * tArgs), bArgs are {@code c.sample.bArgs}. When the generic call passes none, the op's own native
     * default applies: scaling / alpha = {@code T_ARG(0)} else 1.0 (lora_matmul.cpp:49 forward, :209
     * backward; loha_matmul.cpp:51, :175; lokr_matmul.cpp:50, :186; dora_matmul.cpp:51, :173;
     * multi_lora_matmul.cpp:58 {@code T_ARG_OR(0, 1.0)}, :231), transposeWeight = {@code B_ARG(0)}
     * else true (lora_matmul.cpp:50, :210; loha_matmul.cpp:52, :176; lokr_matmul.cpp:51, :187), and
     * dora's eps = {@code T_ARG(2)} else 1e-8 (dora_matmul.cpp:52, :174). lokr's factor1/factor2 iArgs
     * are read from the operands' own shapes by {@link PeftMatmulBound}. Operands arrive in each op's
     * own input order, which is the order {@link PeftMatmulBound}'s methods take.
     */
    /**
     * ADR-0141 case (3)'s finite-terms magnitude of the forward PEFT rows' output 0 ({@link
     * PeftMatmulBound}'s {@code *FiniteMagnitude}: every stage's FINITE terms, not only the last
     * GEMM's), read with the same arguments {@link #peftBounds} reads; null for every other row and
     * for a lokr variant {@link PeftMatmulBound#lokrMatmul} derives no bound for.
     */
    private static INDArray peftForwardFiniteMagnitude(CatalogRow c, INDArray[] inputs) {
        double[] tArgs = tArgDefaultsFor(c);
        double scaling = tArgs.length > 0 ? tArgs[0] : 1.0;
        boolean transposeWeight = c.sample.bArgs.length > 0 ? c.sample.bArgs[0] : true;
        switch (c.build.row) {
            case "lora_matmul":
                return PeftMatmulBound.loraMatmulFiniteMagnitude(inputs[0], inputs[1], inputs[2], inputs[3],
                        scaling, transposeWeight);
            case "loha_matmul":
                return PeftMatmulBound.lohaMatmulFiniteMagnitude(inputs[0], inputs[1], inputs[2], inputs[3],
                        inputs[4], inputs[5], scaling, transposeWeight);
            case "lokr_matmul":
                if (scaling != 1.0 || !transposeWeight) return null;
                return PeftMatmulBound.lokrMatmulFiniteMagnitude(inputs[0], inputs[1], inputs[2], inputs[3],
                        inputs[4]);
            default:
                return null;
        }
    }

    private static INDArray[] peftBounds(CatalogRow c, INDArray[] inputs) {
        int operands;
        switch (c.build.row) {
            case "lora_matmul": operands = 4; break;
            case "lora_matmul_bp": operands = 5; break;
            case "loha_matmul": operands = 6; break;
            case "loha_matmul_bp": operands = 7; break;
            case "lokr_matmul": operands = 5; break;
            case "lokr_matmul_bp": operands = 6; break;
            case "dora_matmul": operands = 5; break;
            case "dora_matmul_bp": operands = 6; break;
            case "multi_lora_matmul": operands = 5; break;
            case "multi_lora_matmul_bp": operands = 6; break;
            default: return null;
        }
        if (inputs.length != operands) {
            throw new IllegalStateException(c.build.row + " expects " + operands + " operands; got " + inputs.length);
        }
        double u = MatmulContractionBound.unitRoundoff(c.dtype);
        double[] tArgs = tArgDefaultsFor(c);
        double scaling = tArgs.length > 0 ? tArgs[0] : 1.0;
        boolean transposeWeight = c.sample.bArgs.length > 0 ? c.sample.bArgs[0] : true;
        double eps = tArgs.length > 2 ? tArgs[2] : DORA_DEFAULT_EPS;
        switch (c.build.row) {
            case "lora_matmul":
                return PeftMatmulBound.loraMatmul(inputs[0], inputs[1], inputs[2], inputs[3], scaling,
                        transposeWeight, u);
            case "lora_matmul_bp":
                return PeftMatmulBound.loraMatmulBackward(inputs[0], inputs[1], inputs[2], inputs[3], inputs[4],
                        scaling, transposeWeight, u);
            case "loha_matmul":
                return PeftMatmulBound.lohaMatmul(inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], inputs[5],
                        scaling, transposeWeight, u);
            case "loha_matmul_bp":
                return PeftMatmulBound.lohaMatmulBackward(inputs[0], inputs[1], inputs[2], inputs[3], inputs[4],
                        inputs[5], inputs[6], scaling, transposeWeight, u);
            case "lokr_matmul":
                return PeftMatmulBound.lokrMatmul(inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], scaling,
                        transposeWeight, u);
            case "lokr_matmul_bp":
                return PeftMatmulBound.lokrMatmulBackward(inputs[0], inputs[1], inputs[2], inputs[3], inputs[4],
                        inputs[5], scaling, transposeWeight, u);
            case "dora_matmul":
                return PeftMatmulBound.doraMatmul(inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], scaling,
                        eps, u);
            case "dora_matmul_bp":
                return PeftMatmulBound.doraMatmulBackward(inputs[0], inputs[1], inputs[2], inputs[3], inputs[4],
                        inputs[5], scaling, eps, u);
            case "multi_lora_matmul":
                return PeftMatmulBound.multiLoraMatmul(inputs[0], inputs[1], inputs[2], inputs[3], inputs[4],
                        scaling, u);
            default: // multi_lora_matmul_bp
                return PeftMatmulBound.multiLoraMatmulBackward(inputs[0], inputs[1], inputs[2], inputs[3],
                        inputs[4], inputs[5], scaling, u);
        }
    }

    private static double scalarDefault(List<ScalarRow> scalars, String name, double fallback) {
        for (ScalarRow s : scalars) {
            if (s.name.equalsIgnoreCase(name)) return s.defaultValue;
        }
        return fallback;
    }
}
