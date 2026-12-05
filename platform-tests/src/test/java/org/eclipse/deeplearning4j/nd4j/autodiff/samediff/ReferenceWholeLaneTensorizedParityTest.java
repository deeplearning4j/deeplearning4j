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

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.util.ArrayList;
import java.util.List;
import java.util.function.Supplier;
import java.util.stream.Stream;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Named;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.api.ops.impl.reduce.bp.CumProdBp;
import org.nd4j.linalg.api.ops.impl.reduce.bp.CumSumBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.CumProd;
import org.nd4j.linalg.api.ops.impl.transforms.custom.CumSum;
import org.nd4j.linalg.api.ops.impl.transforms.custom.TopK;
import org.nd4j.linalg.factory.Nd4j;

/**
 * The reference lane's two presentations agree bit for bit on the rows that need the tensorized carried region.
 *
 * <p>{@code RefWholeLane} declares {@code TensorizedCarriedRegionProvider} ({@code ReferenceKernelLane.h}) and the
 * serial scans and ordered sorts the whole-tensor programs ask for, so the prefix scans (cumsum, cumprod, cumsum_bp,
 * cumprod_bp) and top-k run on BOTH presentations of the reference lane: the whole presentation through the
 * provider's primitives, the streamed one through its per-position scalar programs. {@code evaluateOpOnReferenceLane}
 * runs both, compares them bit for bit, and answers an empty verdict only on a clean match (a disagreement is a
 * MODE_DIVERGENCE verdict, a lane that declines is {@code REFERENCE_DECLINES:}). Each case here therefore asserts:
 * <ul>
 *   <li>the verdict is empty -- the whole presentation no longer declines the row (its old reason was "declares no
 *       TensorizedCarriedRegionProvider") and the two presentations agree;</li>
 *   <li>the value the reference lane wrote is native's own, bit for bit: the serial association, the identity seed
 *       that turns a leading -0.0 into +0.0 under ADD, and the multiply rounded before the add of cumprod_bp's
 *       affine recurrence.</li>
 * </ul>
 * The line extent (70) is not a power of two and exceeds the unrolled fold bound of the lanes that unroll, so a
 * regrouped (Hillis-Steele) scan, which rounds differently, cannot pass.
 *
 * <p><b>Backend scope.</b> The class compares a serial reference with native, so the native fold must itself be the
 * serial one: that is the CPU build's {@code prefix.cpp} host loop. On CUDA native cumsum / cumprod is the tiled
 * Kogge-Stone scan ({@code prefix.cu:37-45, :128-172}), whose regrouped rounding cannot be bit-identical to a serial
 * reference over a 70-element line, so the random rows are skipped on a CUDA backend ({@code assumeTrue} -- they are
 * unverified there, not passing). The four known-answer rows are association-safe at three elements on both backends
 * (a serial segment and a Kogge-Stone round agree over one segment's serial accumulation) and run everywhere.
 *
 * <p>Every case is its own invocation named by its label, so one row's failure leaves the others running and a
 * single row reruns alone ({@code -Dtest.cases.match='^cumsum/FLOAT/exclusive=false'}). The random rows are judged
 * by native alone; a {@code known-answer} row is also held, on BOTH native and the reference lane, to bits worked
 * out by hand, so the assertion fails on the arithmetic itself and needs no second implementation to disagree with.
 * Each is built so a serial, separately rounded fold and a regrouped or fused one give different bits. A floating
 * line of more than two elements is where the lane runs its serial primitives, hence three elements:
 * <ul>
 *   <li>cumsum of {@code [2^24, 1, 1]} (FLOAT) or {@code [2^53, 1, 1]} (DOUBLE), the first integer whose successor
 *       the type cannot hold: each {@code + 1} ties to even and lands back on the large element, so the serial fold
 *       gives the large element three times, while a regrouped scan adds the two ones first and gives
 *       {@code 2^24 + 2} (or {@code 2^53 + 2}) at the last element;</li>
 *   <li>cumprod_bp of {@code x = [1, 1, A]} and {@code g = [0, -1, A]} with {@code A = 1 + 2^-12} (FLOAT) or
 *       {@code 1 + 2^-27} (DOUBLE): the step {@code S = g + x * S'} multiplies {@code A * A}, whose exact product has
 *       a bit below the type's last place. Rounded before the add, as native is built (host
 *       {@code -ffp-contract=off}, device {@code --fmad=false}), the product is {@code 1 + 2^-11}
 *       ({@code 1 + 2^-26}) and {@code S} is {@code 2^-11} ({@code 2^-26}); a fused multiply-add keeps that bit and
 *       gives {@code 2^-11 + 2^-24} ({@code 2^-26 + 2^-54}).</li>
 * </ul>
 */
public class ReferenceWholeLaneTensorizedParityTest {

  private static final long SEED = 20261119L;
  private static final long ROWS = 3;
  private static final long EXTENT = 70;
  private static final DataType[] FLOATS = {DataType.FLOAT, DataType.DOUBLE};
  /** 2^24 and 2^53: the first integers whose successor a FLOAT, or a DOUBLE, cannot hold. */
  private static final float BIG_F = 0x1p24f;
  private static final double BIG_D = 0x1p53;
  /** {@code 1 + 2^-12} and {@code 1 + 2^-27}: the square of each has a bit below the type's last place. */
  private static final float A_F = 1 + 0x1p-12f;
  private static final double A_D = 1 + 0x1p-27;

  private boolean previousHelpers;

  /** Native's plain kernels are the oracle: a vendor helper could associate a scan differently. */
  @BeforeEach
  void setUp() {
    previousHelpers = Nd4j.getEnvironment().helpersAllowed();
    Nd4j.getEnvironment().allowHelpers(false);
  }

  @AfterEach
  void tearDown() {
    Nd4j.getEnvironment().allowHelpers(previousHelpers);
  }

  /**
   * One operation under test: a builder per use, because an op binds its outputs when a context is built from it.
   * {@code knownAnswer} builds the outputs worked out by hand for a known-answer row, and is null for a row that
   * only native judges.
   */
  private static final class Case {
    final String label;
    final Supplier<DynamicCustomOp> op;
    final Supplier<INDArray[]> knownAnswer;

    Case(String label, Supplier<DynamicCustomOp> op) {
      this(label, op, null);
    }

    Case(String label, Supplier<DynamicCustomOp> op, Supplier<INDArray[]> knownAnswer) {
      this.label = label;
      this.op = op;
      this.knownAnswer = knownAnswer;
    }
  }

  /**
   * Values near one with mixed signs (a product neither overflows nor vanishes over the line), reproducible from
   * {@code salt} so the native run and the reference run are handed the very same operands.
   */
  private static INDArray line(DataType type, int salt, boolean leadingNegativeZero) {
    Nd4j.getRandom().setSeed(SEED + salt * 7919L + type.ordinal());
    final INDArray magnitude = Nd4j.rand(type, ROWS, EXTENT).muli(0.2).addi(0.9);
    final INDArray sign = Nd4j.rand(type, ROWS, EXTENT).gt(0.5).castTo(type).muli(2.0).subi(1.0);
    final INDArray out = magnitude.muli(sign);
    if (leadingNegativeZero) out.putScalar(0, 0, -0.0);
    return out;
  }

  /** Every row, each its own invocation named by its label, so a single row reruns alone. */
  static Stream<Arguments> cases() {
    final List<Case> cases = new ArrayList<>();
    for (DataType type : FLOATS) {
      for (boolean exclusive : new boolean[] {false, true}) {
        for (boolean reverse : new boolean[] {false, true}) {
          final String tag = type + "/exclusive=" + exclusive + "/reverse=" + reverse;
          cases.add(new Case("cumsum/" + tag, () -> new CumSum(line(type, 1, true), exclusive, reverse, 1)));
          cases.add(new Case("cumprod/" + tag, () -> new CumProd(line(type, 2, false), exclusive, reverse, 1)));
          cases.add(new Case("cumsum_bp/" + tag, () -> new CumSumBp(line(type, 3, false), line(type, 4, false),
              Nd4j.createUninitialized(type, ROWS, EXTENT), exclusive, reverse, 1)));
          cases.add(new Case("cumprod_bp/" + tag, () -> new CumProdBp(line(type, 5, false), line(type, 6, false),
              Nd4j.createUninitialized(type, ROWS, EXTENT), exclusive, reverse, 1)));
        }
      }
      cases.add(new Case("top_k/" + type, () -> new TopK(line(type, 7, false), 5.0, true)));
    }
    cases.addAll(knownAnswerCases());
    return cases.stream().map(c -> Arguments.of(Named.of(c.label, c)));
  }

  /**
   * The rows with a known answer: a serial, separately rounded fold gives bits that a regrouped or fused one does
   * not. Each holds three elements, the shortest floating line the lane folds through its serial primitives.
   */
  private static List<Case> knownAnswerCases() {
    final List<Case> cases = new ArrayList<>();
    // Each + 1 ties to even and returns to 2^24 (2^53), so the serial fold never leaves it; adding the two ones
    // first gives 2^24 + 2 at the last element.
    cases.add(new Case("cumsum/known-answer/FLOAT/tie-to-even",
        () -> new CumSum(Nd4j.createFromArray(new float[][] {{BIG_F, 1f, 1f}}), false, false, 1),
        () -> new INDArray[] {Nd4j.createFromArray(new float[][] {{BIG_F, BIG_F, BIG_F}})}));
    cases.add(new Case("cumsum/known-answer/DOUBLE/tie-to-even",
        () -> new CumSum(Nd4j.createFromArray(new double[][] {{BIG_D, 1d, 1d}}), false, false, 1),
        () -> new INDArray[] {Nd4j.createFromArray(new double[][] {{BIG_D, BIG_D, BIG_D}})}));
    // S[2] = g[2] = A, S[1] = g[1] + x[2] * S[2] = -1 + fl(A * A) = 2^-11 (fused: 2^-11 + 2^-24) and S[0] = S[1]; the
    // exclusive prefix product of x is 1 everywhere, so the output is S.
    cases.add(new Case("cumprod_bp/known-answer/FLOAT/multiply-rounds-before-add",
        () -> new CumProdBp(Nd4j.createFromArray(new float[][] {{1f, 1f, A_F}}),
            Nd4j.createFromArray(new float[][] {{0f, -1f, A_F}}), Nd4j.createUninitialized(DataType.FLOAT, 1, 3),
            false, false, 1),
        () -> new INDArray[] {Nd4j.createFromArray(new float[][] {{0x1p-11f, 0x1p-11f, A_F}})}));
    cases.add(new Case("cumprod_bp/known-answer/DOUBLE/multiply-rounds-before-add",
        () -> new CumProdBp(Nd4j.createFromArray(new double[][] {{1d, 1d, A_D}}),
            Nd4j.createFromArray(new double[][] {{0d, -1d, A_D}}), Nd4j.createUninitialized(DataType.DOUBLE, 1, 3),
            false, false, 1),
        () -> new INDArray[] {Nd4j.createFromArray(new double[][] {{0x1p-26, 0x1p-26, A_D}})}));
    return cases;
  }

  /** The reference lane's verdict for {@code op}; on a clean match {@code outputs} receives what it wrote. */
  private static String referenceVerdict(DynamicCustomOp op, List<INDArray> outputs) {
    final OpContext context = KernelCatalogConstruction.eagerContextWithOutputs(op);
    try {
      final String verdict = Nd4j.getNativeOps().evaluateOpOnReferenceLane(null, op.opHash(), context.contextPointer());
      for (INDArray output : context.getOutputArrays()) outputs.add(output.dup());
      return verdict;
    } finally {
      try {
        context.close();
      } catch (Exception e) {
        throw new RuntimeException("failed to close the reference-lane OpContext", e);
      }
    }
  }

  private static void assertBitExact(String label, String expectedRole, INDArray expected, String actualRole,
      INDArray actual) {
    assertEquals(expected.dataType(), actual.dataType(), label + ": dtype");
    assertArrayEquals(expected.shape(), actual.shape(), label + ": shape");
    if (expected.dataType() == DataType.DOUBLE) {
      final double[] want = expected.dup().data().asDouble();
      final double[] got = actual.dup().data().asDouble();
      assertEquals(want.length, got.length, label + ": length");
      for (int i = 0; i < want.length; i++)
        assertEquals(Double.doubleToRawLongBits(want[i]), Double.doubleToRawLongBits(got[i]),
            label + ": element " + i + " " + expectedRole + " " + want[i] + " " + actualRole + " " + got[i]);
    } else if (expected.dataType() == DataType.FLOAT) {
      final float[] want = expected.dup().data().asFloat();
      final float[] got = actual.dup().data().asFloat();
      assertEquals(want.length, got.length, label + ": length");
      for (int i = 0; i < want.length; i++)
        assertEquals(Float.floatToRawIntBits(want[i]), Float.floatToRawIntBits(got[i]),
            label + ": element " + i + " " + expectedRole + " " + want[i] + " " + actualRole + " " + got[i]);
    } else {
      assertArrayEquals(expected.dup().data().asLong(), actual.dup().data().asLong(), label + ": values");
    }
  }

  @ParameterizedTest(name = "{0}")
  @MethodSource("cases")
  void wholeAndStreamedPresentationsServeTheTensorizedRowsAndMatchNativeBitForBit(Case c) {
    final INDArray[] nativeOutputs = Nd4j.exec(c.op.get());
    if (c.knownAnswer == null) {
      // Backend scope (the class Javadoc): the serial reference matches native only where native's own fold is the
      // serial one -- the CPU build. CUDA native cumsum/cumprod is the tiled Kogge-Stone scan, which cannot be
      // bit-identical to a serial reference over the 70-element line; the known-answer rows stay ungated.
      assumeTrue(!Nd4j.backends().isCudaAvailable(),
          c.label + ": a random serial-reference row belongs to the CPU build; on CUDA native's own fold is the "
              + "regrouped Kogge-Stone scan, so the row is unverified there, not passing");
    }
    final List<INDArray> reference = new ArrayList<>();
    final String verdict = referenceVerdict(c.op.get(), reference);
    assertFalse(verdict.contains("TensorizedCarriedRegionProvider"),
        c.label + ": the whole presentation still declines the row: " + verdict);
    assertEquals("", verdict,
        c.label + ": the reference lane's presentations must both serve the row and agree bit for bit, got: "
            + verdict);
    assertEquals(nativeOutputs.length, reference.size(), c.label + ": output count");
    if (c.knownAnswer != null) {
      // Native first: it is the control that shows the oracle itself holds the bits worked out by hand.
      final INDArray[] known = c.knownAnswer.get();
      assertEquals(known.length, nativeOutputs.length, c.label + ": known-answer output count");
      for (int i = 0; i < known.length; i++) {
        assertBitExact(c.label + "/native/output" + i + " against the known answer", "known answer", known[i],
            "native", nativeOutputs[i]);
        assertBitExact(c.label + "/reference/output" + i + " against the known answer", "known answer", known[i],
            "reference", reference.get(i));
      }
    }
    for (int i = 0; i < nativeOutputs.length; i++)
      assertBitExact(c.label + "/output" + i, "native", nativeOutputs[i], "reference", reference.get(i));
  }
}
