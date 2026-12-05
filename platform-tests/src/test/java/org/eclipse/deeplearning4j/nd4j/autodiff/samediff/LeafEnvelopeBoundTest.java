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

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeFalse;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.bytedeco.javacpp.DoublePointer;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.factory.Nd4j;

/**
 * The row-level leaf envelope ({@code NativeOps#evaluateOpLeafEnvelopeOnReferenceLane}) against an
 * independent Java replay, and the comparison that consumes it ({@link
 * KernelCatalogComparison#assertNotSignificantBound}).
 *
 * <p>The row is {@code swish_mul_bp}: output 0 is {@code gradOut * y * s * (1 + x * (1 - s))} with
 * {@code s = 1 / (1 + exp(-x))}, which cancels at x = -1.278. There a lane whose EXP leaf is one
 * float ULP from the reference's moves the output by several ULP, far past the flat bound the
 * catalog derives by treating every glue operation as unit gain, although the lane is inside the
 * EXP tolerance the catalog declares. The replay applies the row's own float arithmetic, strict
 * IEEE, to the EXP value displaced by whole lattice steps, which is the claim the envelope makes.
 * The reference lane's EXP is the process libm's {@code expf}, within one ULP of the correctly
 * rounded value, so the replay takes the reference's EXP from the three floats around {@code
 * Math.exp}: the candidates that reproduce the reference output are the possible values, and the
 * envelope must equal the replay's for one of them (for exactly one, wherever the output pins the
 * value down).
 *
 * <p>No injected defect exists in the lane harness (a compiled lane's EXP cannot be perturbed from
 * a test), so the negative control builds the outputs of lanes whose EXP is displaced by 1, 2 and
 * 3 lattice steps and holds the comparison to them: within the declared tolerance it must accept
 * every element, past it it must reject some.
 */
public class LeafEnvelopeBoundTest {

  private static final String ENVELOPE_DECLINES = "ENVELOPE_DECLINES:";
  private static final String SWISH_MUL_BP = "swish_mul_bp";

  /** dL/dz of every sample. y is 1, so {@code gradOut * y} is this value exactly. */
  private static final float GRAD_OUT = 88.49000549316406f;

  /**
   * floor of EXP's declared tolerance, {@code exprCompositionApproximateUlpBound(ExprOp::EXP)}
   * (KernelExprMath.cpp): the whole lattice steps an EXP leaf is displaced by.
   */
  private static final int EXP_RADIUS = 2;

  /** Samples whose reference output pins the EXP value down to one candidate, at least. */
  private static final int MIN_PINNED_SAMPLES = 64;

  private static final int GRID_POINTS = 2048;

  /** Index of the sample at x = -1.0168483257293701f: 5 output ULP against a flat bound of 4. */
  private static final int CANCELLING_SAMPLE = GRID_POINTS;

  private static final Pattern ROW_ULP =
      Pattern.compile("^CONTRACT_ROW_ULP " + SWISH_MUL_BP + " (\\S+) (\\S+)$", Pattern.MULTILINE);
  private static final Pattern ENGINE_POLICY =
      Pattern.compile("^ENGINE_FMA_POLICY (\\S+) (\\S+)$", Pattern.MULTILINE);

  /** One call of the native entry: its verdict and, on an empty verdict, F_0 and the envelope. */
  private static final class Evaluation {
    final String verdict;
    final double[] reference;
    final double[] envelope;

    Evaluation(String verdict, double[] reference, double[] envelope) {
      this.verdict = verdict;
      this.reference = reference;
      this.envelope = envelope;
    }
  }

  /** 2048 points over [-1.30, -0.95] plus the two samples the catalog's cancellation sits at. */
  private static float[] grid() {
    final float[] x = new float[GRID_POINTS + 2];
    for (int i = 0; i < GRID_POINTS; i++) x[i] = (float) (-1.30 + i * (0.35 / (GRID_POINTS - 1)));
    x[CANCELLING_SAMPLE] = -1.0168483257293701f;
    x[CANCELLING_SAMPLE + 1] = -1.2783829f;
    return x;
  }

  private static Evaluation evaluate(DataType type, float[] x, String laneEngine, int outputIndex) {
    final float[] ones = new float[x.length];
    final float[] gradients = new float[x.length];
    Arrays.fill(ones, 1f);
    Arrays.fill(gradients, GRAD_OUT);
    final INDArray xs = Nd4j.createFromArray(x).castTo(type);
    final INDArray ys = Nd4j.createFromArray(ones).castTo(type);
    final INDArray gs = Nd4j.createFromArray(gradients).castTo(type);
    return evaluate(
        DynamicCustomOp.builder(SWISH_MUL_BP).addInputs(xs, ys, gs).build(),
        laneEngine,
        outputIndex,
        x.length);
  }

  private static Evaluation evaluate(DynamicCustomOp op, String laneEngine, int outputIndex, long length) {
    final OpContext context = KernelCatalogConstruction.eagerContextWithOutputs(op);
    try {
      try (DoublePointer envelope = new DoublePointer(length)) {
        final String verdict =
            Nd4j.getNativeOps()
                .evaluateOpLeafEnvelopeOnReferenceLane(
                    null, op.opHash(), context.contextPointer(), laneEngine, outputIndex, envelope, length);
        if (!verdict.isEmpty()) return new Evaluation(verdict, null, null);
        final double[] reference =
            context.getOutputArrays().get(outputIndex).castTo(DataType.DOUBLE).dup('c').data().asDouble();
        final double[] reach = new double[(int) length];
        for (int i = 0; i < reach.length; i++) reach[i] = envelope.get(i);
        return new Evaluation(verdict, reference, reach);
      }
    } finally {
      try {
        context.close();
      } catch (Exception e) {
        throw new RuntimeException("failed to close the leaf-envelope OpContext", e);
      }
    }
  }

  /** The declared row-level ULP bound of swish_mul_bp per lane that composes its EXP leaf. */
  private static Map<String, Double> declaredRowBounds() {
    final String inventory = Nd4j.getNativeOps().kernelSpecCatalogInventoryReport();
    if (inventory.startsWith("CATALOG_INVENTORY_ERROR")) fail(inventory);
    final Map<String, Double> bounds = new LinkedHashMap<>();
    final Matcher m = ROW_ULP.matcher(inventory);
    while (m.find()) bounds.put(m.group(1), Double.parseDouble(m.group(2)));
    return bounds;
  }

  private static List<String> registeredEngines() {
    final String inventory = Nd4j.getNativeOps().kernelSpecCatalogInventoryReport();
    if (inventory.startsWith("CATALOG_INVENTORY_ERROR")) fail(inventory);
    final List<String> engines = new ArrayList<>();
    final Matcher m = ENGINE_POLICY.matcher(inventory);
    while (m.find()) engines.add(m.group(1));
    return engines;
  }

  /**
   * The flat bound KernelCatalogComparison compares a FLOAT32 element of value {@code value} with when its declared
   * {@code declaredUlp} is a leaf share: the comparison's own measure, never restated here.
   */
  private static double flatBound(double declaredUlp, double value) {
    return KernelCatalogComparison.notSignificantBound(DataType.FLOAT, value, 0.0, declaredUlp);
  }

  /** swish_mul_bp output 0 in strict float arithmetic, given the EXP leaf's value for exp(-x). */
  private static float swishInputGradient(float x, float expValue) {
    final float s = 1f / (1f + expValue);
    final float t = 1f - s;
    final float u = x * t;
    final float q = 1f + u;
    return (GRAD_OUT * s) * q;
  }

  /** {@code value} moved {@code |steps|} float-lattice steps up (steps &gt; 0) or down. */
  private static float moved(float value, int steps) {
    float result = value;
    for (int i = 0; i < Math.abs(steps); i++) result = steps > 0 ? Math.nextUp(result) : Math.nextDown(result);
    return result;
  }

  /** The EXP values the reference can hold for exp(-x): the correctly rounded float and its two neighbours. */
  private static float[] expCandidates(float x) {
    final float near = (float) Math.exp(-(double) x);
    return new float[] {moved(near, -1), near, moved(near, 1)};
  }

  /** The candidates whose replayed output is exactly the reference output. */
  private static List<Float> reproducing(float x, double reference) {
    final List<Float> matching = new ArrayList<>();
    for (float candidate : expCandidates(x)) {
      if ((double) swishInputGradient(x, candidate) == reference) matching.add(candidate);
    }
    return matching;
  }

  /** max over the displacements of the EXP value inside its tolerance of |output - undisplaced output|. */
  private static double replayReach(float x, float expValue) {
    final double base = swishInputGradient(x, expValue);
    double reach = 0.0;
    for (int d = -EXP_RADIUS; d <= EXP_RADIUS; d++) {
      if (d == 0) continue;
      reach = Math.max(reach, Math.abs((double) swishInputGradient(x, moved(expValue, d)) - base));
    }
    return reach;
  }

  /** The outputs of a lane whose EXP is {@code steps} lattice steps from {@code expValues}, at {@code index}. */
  private static INDArray laneOutput(float[] x, List<Integer> index, List<Float> expValues, int steps) {
    final float[] out = new float[index.size()];
    for (int k = 0; k < out.length; k++) out[k] = swishInputGradient(x[index.get(k)], moved(expValues.get(k), steps));
    return Nd4j.createFromArray(out);
  }

  /**
   * The envelope equals the independent float replay, wherever the reference output pins the EXP
   * value down and as a member of the replays' set elsewhere; it exceeds the flat bound; and a
   * lane-keyed call displaces exactly the leaves the lane composes.
   */
  @Test
  @Tag("fast")
  public void envelopeEqualsIndependentFloat32ReplayAndExceedsFlatBound() {
    final Map<String, Double> bounds = declaredRowBounds();
    assumeFalse(
        bounds.isEmpty(), "no registered lane composes an approximate leaf of " + SWISH_MUL_BP + " in this artifact");
    final double declared = Collections.max(bounds.values());
    final float[] x = grid();
    final Evaluation delegate = evaluate(DataType.FLOAT, x, null, 0);
    assertEquals("", delegate.verdict, "the delegate reading must answer for " + SWISH_MUL_BP + " output 0");

    int pinned = 0;
    int beyondFlat = 0;
    for (int i = 0; i < x.length; i++) {
      final List<Float> matching = reproducing(x[i], delegate.reference[i]);
      assertFalse(
          matching.isEmpty(),
          "no EXP value within one ULP of exp(-x) reproduces the reference output "
              + delegate.reference[i]
              + " at x="
              + x[i]);
      final List<Double> replayed = new ArrayList<>();
      for (float candidate : matching) replayed.add(replayReach(x[i], candidate));
      assertTrue(
          replayed.contains(delegate.envelope[i]),
          "x="
              + x[i]
              + " reference="
              + delegate.reference[i]
              + " envelope="
              + delegate.envelope[i]
              + " independent replays="
              + replayed);
      if (matching.size() == 1) pinned++;
      if (delegate.envelope[i] > flatBound(declared, delegate.reference[i])) beyondFlat++;
    }
    assertTrue(
        pinned >= MIN_PINNED_SAMPLES,
        "only " + pinned + " samples pin the EXP value down, so the exact comparison ran on too few");
    assertTrue(beyondFlat > 0, "the envelope never exceeds the flat bound " + declared + " ULP: the row has no cancellation");

    // Whichever of the three EXP candidates the reference holds at x = -1.0168483257293701f, the
    // envelope is 5 output ULP of [4, 8), against the 4 ULP of the flat bound.
    assertEquals(5 * 0x1p-21, delegate.envelope[CANCELLING_SAMPLE], "envelope at x=-1.0168483257293701f");
    assertTrue(
        delegate.envelope[CANCELLING_SAMPLE] > flatBound(declared, delegate.reference[CANCELLING_SAMPLE]),
        "the envelope at x=-1.0168483257293701f must exceed the flat bound of " + declared + " ULP");

    for (String engine : bounds.keySet()) {
      final Evaluation laneKeyed = evaluate(DataType.FLOAT, x, engine, 0);
      assertEquals("", laneKeyed.verdict, engine + " composes the EXP leaf, so the lane-keyed call must answer");
      assertArrayEquals(delegate.reference, laneKeyed.reference, engine + ": reference output");
      assertArrayEquals(delegate.envelope, laneKeyed.envelope, engine + ": envelope");
    }
  }

  /**
   * The comparison with the envelope accepts a lane whose EXP is within the declared tolerance at
   * every element and rejects one past it; the flat bound alone rejects the former, which is the
   * defect the envelope removes. The outputs are those of lanes whose EXP is displaced by 1, 2
   * (inside) and 3 (outside) lattice steps at the samples whose reference output pins the lane's
   * EXP value down.
   */
  @Test
  @Tag("fast")
  public void comparisonAcceptsLeavesInsideTheToleranceAndRejectsOutside() {
    final Map<String, Double> bounds = declaredRowBounds();
    assumeFalse(
        bounds.isEmpty(), "no registered lane composes an approximate leaf of " + SWISH_MUL_BP + " in this artifact");
    final double declared = Collections.max(bounds.values());
    final float[] x = grid();
    final Evaluation delegate = evaluate(DataType.FLOAT, x, null, 0);
    assertEquals("", delegate.verdict, "the delegate reading must answer for " + SWISH_MUL_BP + " output 0");

    final List<Integer> index = new ArrayList<>();
    final List<Float> expValues = new ArrayList<>();
    for (int i = 0; i < x.length; i++) {
      final List<Float> matching = reproducing(x[i], delegate.reference[i]);
      if (matching.size() == 1) {
        index.add(i);
        expValues.add(matching.get(0));
      }
    }
    assertTrue(index.size() >= MIN_PINNED_SAMPLES, "only " + index.size() + " samples pin the EXP value down");

    final float[] reference = new float[index.size()];
    final double[] allowance = new double[index.size()];
    for (int k = 0; k < reference.length; k++) {
      reference[k] = (float) delegate.reference[index.get(k)];
      allowance[k] = delegate.envelope[index.get(k)];
    }
    final INDArray expected = Nd4j.createFromArray(reference);

    for (int d = -EXP_RADIUS; d <= EXP_RADIUS; d++) {
      if (d == 0) continue;
      final INDArray lane = laneOutput(x, index, expValues, d);
      KernelCatalogComparison.assertNotSignificantBound(
          "EXP displaced by " + d + " lattice steps", expected, lane, declared, 0.0, allowance);
    }

    int rejectedByFlat = 0;
    for (int d = -EXP_RADIUS; d <= EXP_RADIUS; d++) {
      if (d == 0) continue;
      final INDArray lane = laneOutput(x, index, expValues, d);
      try {
        KernelCatalogComparison.assertNotSignificantBound(
            "EXP displaced by " + d + " lattice steps, flat bound", expected, lane, declared, 0.0, null);
      } catch (AssertionError flatRejects) {
        rejectedByFlat++;
      }
    }
    assertTrue(
        rejectedByFlat > 0,
        "the flat bound of " + declared + " ULP alone must reject some lane inside the EXP tolerance");

    for (int d : new int[] {-(EXP_RADIUS + 1), EXP_RADIUS + 1}) {
      final INDArray defective = laneOutput(x, index, expValues, d);
      assertThrows(
          AssertionError.class,
          () ->
              KernelCatalogComparison.assertNotSignificantBound(
                  "EXP displaced past its tolerance", expected, defective, declared, 0.0, allowance),
          "a lane whose EXP is " + (EXP_RADIUS + 1) + " ULP from the reference's must be rejected");
    }
  }

  /** Calls the envelope does not apply to name their reason, and the arguments' contract holds. */
  @Test
  @Tag("fast")
  public void declinesWithANamedReason() {
    final float[] x = {1f, 2f, 3f};

    // Output 1 of swish_mul_bp is summed over the axes y broadcasts along.
    final Evaluation summed = evaluate(DataType.FLOAT, x, null, 1);
    assertTrue(summed.verdict.startsWith(ENVELOPE_DECLINES), "output 1 verdict: " + summed.verdict);
    assertTrue(summed.verdict.contains("sums over the axes"), "output 1 verdict: " + summed.verdict);

    // A row with no declared-approximate leaf.
    final INDArray a = Nd4j.createFromArray(1f, 2f, 3f);
    final INDArray b = Nd4j.createFromArray(4f, 5f, 6f);
    final Evaluation noLeaf = evaluate(DynamicCustomOp.builder("add").addInputs(a, b).build(), null, 0, 3);
    assertTrue(noLeaf.verdict.startsWith(ENVELOPE_DECLINES), "add verdict: " + noLeaf.verdict);

    // A lane that neither composes the row's EXP leaf nor evaluates it with the target's own library
    // (CONTRACT_ROW_VENDOR_ULP, the central declaration of TranscendentalUlpBounds.h) has no leaf to displace.
    final Map<String, Double> bounds = declaredRowBounds();
    final String inventory = TranscendentalUlp.inventoryReport();
    for (String engine : registeredEngines()) {
      if (bounds.containsKey(engine)) continue;
      if (TranscendentalUlp.rowBound(SWISH_MUL_BP, engine, DataType.FLOAT, inventory) != null) continue;
      final Evaluation exact = evaluate(DataType.FLOAT, x, engine, 0);
      assertTrue(exact.verdict.startsWith(ENVELOPE_DECLINES), engine + " verdict: " + exact.verdict);
    }

    // No context at all.
    assertEquals(
        "REJECTED:null context",
        Nd4j.getNativeOps().evaluateOpLeafEnvelopeOnReferenceLane(null, 0L, null, null, 0, null, 0L));
  }

  /** A DOUBLE row is displaced and measured in DOUBLE: its envelope is DOUBLE-sized, not float-sized. */
  @Test
  @Tag("fast")
  public void doubleRowIsNotNarrowedToFloat() {
    final Evaluation evaluation = evaluate(DataType.DOUBLE, grid(), null, 0);
    assertEquals("", evaluation.verdict, "the delegate reading must answer for a DOUBLE " + SWISH_MUL_BP + " row");
    double largest = 0.0;
    for (double reach : evaluation.envelope) {
      assertTrue(Double.isFinite(reach) && reach >= 0.0, "envelope element " + reach);
      largest = Math.max(largest, reach);
    }
    assertTrue(largest > 0.0, "a DOUBLE row's EXP displacement must move its output");
    assertTrue(largest < 1e-9, "a DOUBLE row's envelope is DOUBLE-sized, got " + largest);
  }

  private static final String LOG_POISSON_LOSS = "log_poisson_loss";

  /** The declared row-level ULP bound of {@code row} per lane that composes one of its approximate leaves. */
  private static Map<String, Double> declaredRowBounds(String row) {
    final String inventory = Nd4j.getNativeOps().kernelSpecCatalogInventoryReport();
    if (inventory.startsWith("CATALOG_INVENTORY_ERROR")) fail(inventory);
    final Pattern rowUlp =
        Pattern.compile("^CONTRACT_ROW_ULP " + Pattern.quote(row) + " (\\S+) (\\S+)$", Pattern.MULTILINE);
    final Map<String, Double> bounds = new LinkedHashMap<>();
    final Matcher m = rowUlp.matcher(inventory);
    while (m.find()) bounds.put(m.group(1), Double.parseDouble(m.group(2)));
    return bounds;
  }

  /**
   * A loss-reduction row (rulings 08b7a19a / ebc472a0) over integral inputs with a floating output, the OpenVINO
   * log_poisson_loss BYTE and UBYTE cells (msg abb6a363). Under reductionMode NONE output j is
   * {@code w_j * (exp(c_j) - z_j * c_j)}. A lane whose EXP leaf is one float ULP from the reference's moves output j
   * by {@code |w_j| * ulp(exp(c_j))}: the envelope covers that share and the comparison accepts the lane. Where E
   * cancels ({@code cancelling}: element 0 is c=5, z=33, w=-109, so E = -16.59) that share is past the flat bound,
   * which alone rejects the lane. A lane displaced to four times max(envelope, flat) stays rejected.
   */
  private static void checkLossRow(
      DataType type, int[] c, int[] z, int[] w, double declared, boolean cancelling) {
    final INDArray logPredictions = Nd4j.createFromArray(c).castTo(type);
    final INDArray weights = Nd4j.createFromArray(w).castTo(type);
    final INDArray labels = Nd4j.createFromArray(z).castTo(type);
    final DynamicCustomOp op =
        DynamicCustomOp.builder(LOG_POISSON_LOSS)
            .addInputs(logPredictions, weights, labels)
            .addIntegerArguments(0, 0)
            .build();
    final Evaluation evaluation = evaluate(op, null, 0, c.length);
    assertEquals("", evaluation.verdict, type + ": the loss envelope must answer for " + LOG_POISSON_LOSS + " output 0");
    final float[] reference = new float[c.length];
    final float[] inside = new float[c.length];
    final float[] outside = new float[c.length];
    final double[] share = new double[c.length];
    for (int j = 0; j < c.length; j++) {
      reference[j] = (float) evaluation.reference[j];
      share[j] = Math.abs((double) w[j]) * Math.ulp((float) Math.exp(c[j]));
      assertTrue(
          evaluation.envelope[j] >= share[j],
          type + " element " + j + ": envelope " + evaluation.envelope[j] + " below the one-ULP EXP share " + share[j]);
      inside[j] = (float) (evaluation.reference[j] + share[j]);
      outside[j] =
          (float)
              (evaluation.reference[j]
                  + 4.0 * Math.max(evaluation.envelope[j], flatBound(declared, evaluation.reference[j])));
    }
    final INDArray expected = Nd4j.createFromArray(reference);
    final INDArray insideLane = Nd4j.createFromArray(inside);
    KernelCatalogComparison.assertNotSignificantBound(
        type + " " + LOG_POISSON_LOSS + ", EXP one ULP off", expected, insideLane, declared, 0.0, evaluation.envelope);
    if (cancelling) {
      assertTrue(
          share[0] > flatBound(declared, evaluation.reference[0]),
          type + ": the cancelling element's EXP share " + share[0] + " must exceed the flat bound of " + declared
              + " ULP");
      assertThrows(
          AssertionError.class,
          () ->
              KernelCatalogComparison.assertNotSignificantBound(
                  type + " " + LOG_POISSON_LOSS + ", flat bound", expected, insideLane, declared, 0.0, null),
          type + ": the flat bound alone must reject the lane whose EXP is one ULP off at the cancelling element");
    }
    final INDArray outsideLane = Nd4j.createFromArray(outside);
    assertThrows(
        AssertionError.class,
        () ->
            KernelCatalogComparison.assertNotSignificantBound(
                type + " " + LOG_POISSON_LOSS + ", past the envelope", expected, outsideLane, declared, 0.0,
                evaluation.envelope),
        type + ": a lane value four times past max(envelope, flat) must be rejected");
  }

  /** log_poisson_loss over BYTE and UBYTE inputs: the envelope admits the EXP leaf's share, never more. */
  @Test
  @Tag("fast")
  public void lossRowEnvelopeAdmitsLeafShareAndRejectsPastIt() {
    final Map<String, Double> bounds = declaredRowBounds(LOG_POISSON_LOSS);
    assumeFalse(
        bounds.isEmpty(), "no registered lane composes an approximate leaf of " + LOG_POISSON_LOSS + " in this artifact");
    final double declared = Collections.max(bounds.values());
    // Element 0 is the BYTE[95] cell: c=5, z=33, w=-109.
    checkLossRow(
        DataType.BYTE,
        new int[] {5, 4, 6, 5, 3, 5, 2, 5},
        new int[] {33, 30, 40, 20, 25, 33, 10, 33},
        new int[] {-109, -100, -120, -90, -109, 100, -50, 109},
        declared,
        true);
    // Element 0 is the UBYTE[225] cell: c=77, z=144, w=238 (no cancellation; the EXP share spans binades).
    checkLossRow(
        DataType.UBYTE,
        new int[] {77, 5, 20, 50},
        new int[] {144, 33, 7, 200},
        new int[] {238, 109, 3, 90},
        declared,
        false);
  }

  /** A HALF or BFLOAT16 row answers in storage units or declines by name; it never fails. */
  @Test
  @Tag("fast")
  public void narrowStorageAnswersOrDeclines() {
    for (DataType type : new DataType[] {DataType.HALF, DataType.BFLOAT16}) {
      final Evaluation evaluation = evaluate(type, grid(), null, 0);
      if (evaluation.verdict.isEmpty()) {
        for (double reach : evaluation.envelope) {
          assertTrue(Double.isFinite(reach) && reach >= 0.0, type + ": envelope element " + reach);
        }
      } else {
        assertTrue(
            KernelCatalogComparison.isLeafEnvelopeDecline(evaluation.verdict),
            type + ": the verdict is neither an answer nor a decline: " + evaluation.verdict);
      }
    }
  }
}
