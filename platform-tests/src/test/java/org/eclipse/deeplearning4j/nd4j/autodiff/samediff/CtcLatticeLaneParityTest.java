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

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.api.ops.impl.loss.CtcLoss;
import org.nd4j.linalg.api.ops.impl.loss.bp.CtcLossBp;
import org.nd4j.linalg.factory.Nd4j;

/**
 * {@code ctc_loss} and {@code ctc_loss_grad} on the central forward-backward lattice
 * ({@code CtcLatticeTemplates.h}, hooks {@code CtcStageHooks.h}; ADR-0184 decision 3 retired the delegation-only CTC
 * kind) against plain native execution, through the reference lane's two presentations and every compiled lane.
 *
 * <p>The lattice is ONE composition of the carried-region primitives: alpha as a carried region over the frames, beta
 * the mirror walk, the loss and the gradient composed exactly as native composes them (the blank-extended label row,
 * the log-sum-exps of {@code CtcContract.h} with a storage rounding after every native operation, the per-class
 * gradient fold in ascending state order, the {@code sd_exp} finalize). A streamed lane (the exact index bridge) runs
 * it as one {@code CarriedRegion} invocation per batch element; a whole-space lane that declares the
 * {@code TensorizedCarriedRegionProvider} runs it as the tensorized region over every sample at once. Both run the same
 * expression graphs, so both are held to native's own bits (a lane's declared log / exp ULP bound applies when the
 * catalog states one for the row; none is stated for these body-less rows, so the comparison is exact).
 *
 * <p>What the matrix covers, per operation and per floating dtype (HALF and BFLOAT16 widen to a FLOAT compute and round
 * where native's own type rounds):
 * <ul>
 *   <li>repeated labels (a repeat needs a blank between its two states: the skip transition is closed), an infeasible
 *       sample (loss +infinity, gradient frames NaN as native's {@code exp(x) - exp(-inf + inf - x)}) and the minimal
 *       feasible ones;</li>
 *   <li>every blank-index variant: 0, a middle class, the last class, -1 and K (the last class) and a value far past K;</li>
 *   <li>variable label and logit lengths: shorter than the padded extents, longer than them (clamped to T and S),
 *       a label length above the frame count (truncated to it), an empty label (length 0 or negative), an empty
 *       input, padded labels that are not classes at all (never read by native, never addressed by the lattice);</li>
 *   <li>one frame, two classes (every label is the same class), a sequence long enough to be cut into stages on a lane
 *       that unrolls its loop, raw (not log-softmax) logits, logits of probability zero ({@code -infinity});</li>
 *   <li>label and length arrays of INT32 and INT64 in every combination (each is read at its own type);</li>
 *   <li>the reductions a loss is consumed through (none, sum, mean), the downstream rows sharing the compiled plan.</li>
 * </ul>
 *
 * <p>Where each lane stands (the program-primitive table, ProgramPrimitives.cpp):
 * <ul>
 *   <li>streamed lanes, {@code CarriedRegion}: cpu_mlir, triton, nvrtc, ptx, vulkan;</li>
 *   <li>whole-space lanes with the tensorized carried region: the reference lane's whole presentation, mlx, stablehlo
 *       (tpu), openvino;</li>
 *   <li>whole-space lanes without it (arm acl, android nnapi, onednn graph): decline with the carried-region reason,
 *       the native op runs.</li>
 * </ul>
 * A lane runs a case only where its census cell is {@code CENTRAL_TYPED_ADMISSION}; a lane-level type fact (a dtype the
 * lane does not take) runs native and is skipped, never failed. FLOAT is required of every serving lane, except that a
 * lane whose only decline is the approximate-transcendental permission (a vendor exp / log stated under it) is allowed
 * to decline FLOAT for that alone.
 */
@Isolated("Toggles the process-wide helper switch")
class CtcLatticeLaneParityTest {

  private static final long SEED = 20261119L;

  private static final String LOSS = "ctc_loss";
  private static final String GRADIENT = "ctc_loss_grad";
  private static final String[] ROWS = {LOSS, GRADIENT};
  private static final DataType[] FLOATS = {DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE};

  private static final String OUT = "out";

  /** The lanes the table says carry the lattice: streamed (index bridge) and whole-space (tensorized region). */
  private static final LaneUnderTest[] SERVING_LANES = {
      LaneUnderTest.CPU_MLIR, LaneUnderTest.TRITON, LaneUnderTest.NVRTC, LaneUnderTest.PTX, LaneUnderTest.VULKAN,
      LaneUnderTest.MLX, LaneUnderTest.TPU, LaneUnderTest.OPENVINO};

  /** The whole-space lanes without the tensorized carried region: they carry no lattice and decline it. */
  private static final LaneUnderTest[] REGIONLESS_LANES = {
      LaneUnderTest.ARM_ACL, LaneUnderTest.ANDROID_NNAPI, LaneUnderTest.ONEDNN_GRAPH};

  /** CtcStageHooks.h ctc_stage::laneReason: what a lane that carries no region for the lattice answers. */
  private static final String NO_TENSORIZED_REGION = "declares no TensorizedCarriedRegionProvider";
  private static final String NO_INDEX_BRIDGE = "no exact scalar index/value representation bridge";

  /** The detail NumericsPermission.h gives a vendor primitive the lane states only under the
   *  approximate-transcendental permission. */
  private static final String PERMISSION_DECLINE = "approximate-transcendental permission";

  private static final Set<String> STREAMED_TOKENS =
      new HashSet<>(Arrays.asList("LOOP", "WIDEN", "NARROW", "FILL", "BROADCAST", "SELECT"));
  private static final Set<String> WHOLE_TOKENS =
      new HashSet<>(Arrays.asList("LOOP", "WIDEN", "NARROW", "FILL", "BROADCAST", "TAKE", "IOTA", "SELECT"));

  private boolean previousHelpers;

  /** Native's plain kernels are the oracle; no vendor lists the CTC ops (cuDNN's CTC loss computes on its own softmax). */
  @BeforeEach
  void setUp() {
    previousHelpers = Nd4j.getEnvironment().helpersAllowed();
    Nd4j.getEnvironment().allowHelpers(false);
  }

  @AfterEach
  void tearDown() {
    Nd4j.getEnvironment().allowHelpers(previousHelpers);
  }

  // ------------------------------------------------------------------------------------------------------------
  // Inputs: one call as plain Java arrays, so native, the reference lane and every compiled lane see the same values
  // ------------------------------------------------------------------------------------------------------------

  private static final class Call {
    final String name;
    final int batch;
    final int frames;
    final int classes;
    final int maxLabels;
    /**
     * The blank as the op is given it, the full 64-bit integer argument; the contract normalizes it into [0, classes),
     * else the last class, before any narrowing.
     */
    final long blank;
    final double[] logits;
    final long[] labels;
    final long[] labelLengths;
    final long[] inputLengths;

    Call(String name, int batch, int frames, int classes, int maxLabels, long blank, double[] logits, long[] labels,
         long[] labelLengths, long[] inputLengths) {
      this.name = name;
      this.batch = batch;
      this.frames = frames;
      this.classes = classes;
      this.maxLabels = maxLabels;
      this.blank = blank;
      this.logits = logits;
      this.labels = labels;
      this.labelLengths = labelLengths;
      this.inputLengths = inputLengths;
    }

    /** labels, logits, label lengths, input lengths -- the op's own operand order -- at the given types. */
    INDArray[] operands(DataType logitType, DataType labelType, DataType lengthType) {
      return new INDArray[] {
          Nd4j.createFromArray(labels).reshape('c', batch, maxLabels).castTo(labelType).dup('c'),
          Nd4j.createFromArray(logits).reshape('c', batch, frames, classes).castTo(logitType).dup('c'),
          Nd4j.createFromArray(labelLengths).castTo(lengthType).dup('c'),
          Nd4j.createFromArray(inputLengths).castTo(lengthType).dup('c')};
    }

    Map<String, INDArray> placeholders(DataType logitType, DataType labelType, DataType lengthType) {
      final INDArray[] operands = operands(logitType, labelType, lengthType);
      final Map<String, INDArray> placeholders = new HashMap<>();
      placeholders.put("labels", operands[0]);
      placeholders.put("logits", operands[1]);
      placeholders.put("labelLengths", operands[2]);
      placeholders.put("inputLengths", operands[3]);
      return placeholders;
    }
  }

  private static int normalizedBlank(long blank, int classes) {
    return blank >= 0 && blank < classes ? (int) blank : classes - 1;
  }

  private static int[] nonBlankClasses(int classes, long blank) {
    final int effective = normalizedBlank(blank, classes);
    final int[] out = new int[classes - 1];
    int n = 0;
    for (int c = 0; c < classes; c++) {
      if (c != effective) out[n++] = c;
    }
    return out;
  }

  /** Per-frame values {@code spread * (u - 1/2)}, log-softmax normalized when asked: the logits the op documents. */
  private static double[] logits(Random rng, int batch, int frames, int classes, double spread, boolean normalized) {
    final double[] v = new double[batch * frames * classes];
    for (int f = 0; f < batch * frames; f++) {
      double max = Double.NEGATIVE_INFINITY;
      for (int k = 0; k < classes; k++) {
        v[f * classes + k] = spread * (rng.nextDouble() - 0.5);
        max = Math.max(max, v[f * classes + k]);
      }
      if (!normalized) continue;
      double sum = 0.0;
      for (int k = 0; k < classes; k++) sum += Math.exp(v[f * classes + k] - max);
      final double lse = max + Math.log(sum);
      for (int k = 0; k < classes; k++) v[f * classes + k] -= lse;
    }
    return v;
  }

  /**
   * Labels drawn from the non-blank classes; every position at or past a sample's (raw) label length is padding that is
   * not a class at all (native never reads it; the lattice must never address the logits through it).
   */
  private static long[] randomLabels(Random rng, int batch, int maxLabels, int[] nonBlank, long[] labelLengths) {
    final long[] labels = new long[batch * maxLabels];
    for (int b = 0; b < batch; b++) {
      for (int j = 0; j < maxLabels; j++) {
        final boolean padding = j >= Math.max(labelLengths[b], 0L);
        labels[b * maxLabels + j] = padding ? (j % 2 == 0 ? 77L : -5L) : nonBlank[rng.nextInt(nonBlank.length)];
      }
    }
    return labels;
  }

  private static long[] column(long[][] pairs, int index) {
    final long[] out = new long[pairs.length];
    for (int i = 0; i < pairs.length; i++) out[i] = pairs[i][index];
    return out;
  }

  /** Lengths (label, input) of the mixed call: every clamp, truncation and empty rule of CtcContract.h. */
  private static final long[][] MIXED_WITH_EMPTY = {
      {3, 9},    // full
      {4, 7},    // every label, a shorter input
      {2, 12},   // an input longer than the padded frames (clamped to them)
      {6, 9},    // a label length above the padded labels (clamped to them)
      {0, 9},    // an empty label: loss -infinity, zero gradient
      {3, 0},    // an empty input
      {-1, 9},   // a negative label length (empty)
      {3, 4},    // a short input
      {4, 3}};   // a label length above the frame count (truncated to it)
  private static final long[][] MIXED_NONEMPTY = {{3, 9}, {4, 7}, {2, 12}, {6, 9}, {1, 1}, {4, 3}};

  /** The general call: five classes, nine frames, four labels; the lengths above. */
  private static Call mixed(String name, long blank, boolean withEmpty, boolean normalized, double spread, long salt) {
    final long[][] lengths = withEmpty ? MIXED_WITH_EMPTY : MIXED_NONEMPTY;
    final int batch = lengths.length;
    final int frames = 9;
    final int classes = 5;
    final int maxLabels = 4;
    final Random rng = new Random(SEED + salt);
    final long[] labelLengths = column(lengths, 0);
    return new Call(name, batch, frames, classes, maxLabels, blank,
        logits(rng, batch, frames, classes, spread, normalized),
        randomLabels(rng, batch, maxLabels, nonBlankClasses(classes, blank), labelLengths), labelLengths,
        column(lengths, 1));
  }

  /** Repeated labels: a repeat needs a blank between its states; one sample cannot be aligned at all. */
  private static Call repeated(long blank) {
    final int frames = 12;
    final int classes = 4;
    final int maxLabels = 4;
    final int[] nb = nonBlankClasses(classes, blank);
    final long a = nb[0];
    final long b = nb[1];
    final long c = nb[2];
    final long[][] labelRows = {
        {a, a, b, b}, {b, b, b, b}, {a, b, a, b}, {c, c, c, a}, {a, a, a, a}, {a, a, b, b}, {a, a, b, b}, {a, b, b, c}};
    final long[][] lengths = {
        {4, 12},  // two repeats
        {4, 12},  // three repeats
        {4, 12},  // alternating, no repeat
        {3, 12},  // a repeated prefix
        {4, 5},   // needs 7 frames: no alignment (loss +infinity, gradient frames NaN)
        {4, 7},   // feasible with one frame to spare
        {4, 6},   // exactly the minimal feasible frame count
        {4, 5}};  // a repeat in the middle, exactly minimal
    final int batch = labelRows.length;
    final long[] labels = new long[batch * maxLabels];
    for (int i = 0; i < batch; i++) System.arraycopy(labelRows[i], 0, labels, i * maxLabels, maxLabels);
    final Random rng = new Random(SEED + 11);
    return new Call("repeated", batch, frames, classes, maxLabels, blank,
        logits(rng, batch, frames, classes, 3.0, true), labels, column(lengths, 0), column(lengths, 1));
  }

  /** One frame: the lattice is its initial column and the backward walk its first step. */
  private static Call singleFrame(long blank) {
    final int frames = 1;
    final int classes = 3;
    final int maxLabels = 2;
    final int[] nb = nonBlankClasses(classes, blank);
    final long[][] lengths = {{1, 1}, {2, 1}, {2, 3}, {0, 1}, {1, 0}};
    final int batch = lengths.length;
    final long[] labels = new long[batch * maxLabels];
    for (int i = 0; i < batch; i++) {
      labels[i * maxLabels] = nb[0];
      labels[i * maxLabels + 1] = nb[1];
    }
    final Random rng = new Random(SEED + 13);
    return new Call("singleFrame", batch, frames, classes, maxLabels, blank,
        logits(rng, batch, frames, classes, 3.0, true), labels, column(lengths, 0), column(lengths, 1));
  }

  /** Two classes: the blank and one label class, so every label repeats the previous one. */
  private static Call twoClasses(long blank) {
    final int frames = 8;
    final int classes = 2;
    final int maxLabels = 3;
    final int only = nonBlankClasses(classes, blank)[0];
    final long[][] lengths = {{3, 8}, {2, 8}, {1, 8}, {3, 4}};
    final int batch = lengths.length;
    final long[] labels = new long[batch * maxLabels];
    Arrays.fill(labels, only);
    final Random rng = new Random(SEED + 17);
    return new Call("twoClasses", batch, frames, classes, maxLabels, blank,
        logits(rng, batch, frames, classes, 3.0, true), labels, column(lengths, 0), column(lengths, 1));
  }

  /** Logits that are not log-softmax (the op uses them as log-probabilities, unchecked), positive ones included. */
  private static Call rawLogits(long blank) {
    return mixed("rawLogits", blank, true, false, 6.0, 19);
  }

  /** Logits of probability zero ({@code -infinity}) at frames and classes the labels reach. */
  private static Call zeroProbability(long blank) {
    final Call base = mixed("zeroProbability", blank, true, true, 2.0, 23);
    for (int b = 0; b < base.batch; b++) {
      final int frame = (2 * b) % base.frames;
      base.logits[(b * base.frames + frame) * base.classes + (b % base.classes)] = Double.NEGATIVE_INFINITY;
    }
    // the first frame of sample 0 cannot start its first label
    base.logits[(int) base.labels[0]] = Double.NEGATIVE_INFINITY;
    return base;
  }

  /** A sequence long enough to be cut into stages on a lane that unrolls its loop into the graph it traces. */
  private static Call longSequence(long blank) {
    final int frames = 40;
    final int classes = 6;
    final int maxLabels = 7;
    final long[][] lengths = {{7, 40}, {5, 33}, {7, 20}};
    final int batch = lengths.length;
    final Random rng = new Random(SEED + 29);
    final long[] labelLengths = column(lengths, 0);
    return new Call("longSequence", batch, frames, classes, maxLabels, blank,
        logits(rng, batch, frames, classes, 3.0, true),
        randomLabels(rng, batch, maxLabels, nonBlankClasses(classes, blank), labelLengths), labelLengths,
        column(lengths, 1));
  }

  /** What every compiled lane runs per (row, dtype): each family once, the blank rotated through the variants. */
  private static List<Call> laneCalls(DataType dtype) {
    final List<Call> calls = new ArrayList<>();
    calls.add(mixed("mixed", 0, true, true, 2.0, 1));
    calls.add(repeated(3));
    calls.add(singleFrame(0));
    calls.add(twoClasses(1));
    calls.add(rawLogits(2));
    calls.add(zeroProbability(-1));
    if (dtype == DataType.FLOAT || dtype == DataType.DOUBLE) calls.add(longSequence(6));
    return calls;
  }

  /** What the reference lane runs per (row, dtype): every family at several blanks (no lane compile, so it is cheap). */
  private static List<Call> referenceCalls(DataType dtype) {
    final List<Call> calls = new ArrayList<>();
    for (int blank : new int[] {0, 1, 2, 3, 4, -1, 5, 12}) calls.add(mixed("mixed", blank, true, true, 2.0, 1));
    for (int blank : new int[] {0, 1, 3, -1, 4}) calls.add(repeated(blank));
    for (int blank : new int[] {0, 1, 2, 3}) calls.add(singleFrame(blank));
    for (int blank : new int[] {0, 1, 2, -1}) calls.add(twoClasses(blank));
    for (int blank : new int[] {0, 4, 7}) calls.add(rawLogits(blank));
    for (int blank : new int[] {0, 2, -1}) calls.add(zeroProbability(blank));
    if (dtype == DataType.FLOAT || dtype == DataType.DOUBLE) {
      for (int blank : new int[] {0, 5, 6}) calls.add(longSequence(blank));
    }
    return calls;
  }

  // ------------------------------------------------------------------------------------------------------------
  // Native ground truth and the compiled-lane run
  // ------------------------------------------------------------------------------------------------------------

  /** The operation under test; a gradient's output is pre-filled with NaN so an element no program writes shows. */
  private static DynamicCustomOp operation(String row, INDArray[] operands, long blank) {
    final DynamicCustomOp.DynamicCustomOpsBuilder builder =
        DynamicCustomOp.builder(row).addInputs(operands).addIntegerArguments(blank);
    if (GRADIENT.equals(row)) {
      builder.addOutputs(Nd4j.valueArrayOf(operands[1].shape(), Double.NaN, operands[1].dataType()));
    }
    return builder.build();
  }

  /** Native's own result: the plain kernel, helpers disabled. */
  private static INDArray nativeOutput(String row, Call call, DataType logitType, DataType labelType,
                                       DataType lengthType) {
    final DynamicCustomOp op = operation(row, call.operands(logitType, labelType, lengthType), call.blank);
    final INDArray[] outputs = Nd4j.exec(op);
    Nd4j.getExecutioner().commit();
    return outputs[0].dup();
  }

  private static void buildLattice(SameDiff sd, String row, Call call, DataType logitType, DataType labelType,
                                   DataType lengthType) {
    final SDVariable labels = sd.placeHolder("labels", labelType, call.batch, call.maxLabels);
    final SDVariable logits = sd.placeHolder("logits", logitType, call.batch, call.frames, call.classes);
    final SDVariable labelLengths = sd.placeHolder("labelLengths", lengthType, call.batch);
    final SDVariable inputLengths = sd.placeHolder("inputLengths", lengthType, call.batch);
    final SDVariable out = LOSS.equals(row)
        ? new CtcLoss(sd, labels, logits, labelLengths, inputLengths, call.blank).outputVariable()
        : new CtcLossBp(sd, labels, logits, labelLengths, inputLengths, call.blank).outputVariable();
    sd.updateVariableNameAndReference(out, OUT);
  }

  /** The lane's result for one call against native's: the row's declared bound when the catalog states one, else bits. */
  private static void runInLane(LaneUnderTest lane, String row, Call call, DataType logitType, DataType labelType,
                                DataType lengthType) {
    final String context = lane + ":" + row + ":" + logitType + ":labels=" + labelType + ":lengths=" + lengthType
        + ":" + call.name + ":blank=" + call.blank;
    final INDArray expected = nativeOutput(row, call, logitType, labelType, lengthType);
    final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
    final Runnable restoreEnvironment = lane.applyEnvironment();
    try (SameDiff sd = SameDiff.create();
         DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
             DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT | DspDiagnostics.FALLBACK
                 | DspDiagnostics.GRAPH_REPLAY)) {
      InferenceSession.setDynamicShapePlanEnabled(true);
      DspDiagnostics.clear();
      DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);
      buildLattice(sd, row, call, logitType, labelType, lengthType);
      sd.setGraphExecutionMode(lane.mode);
      sd.setDspAutoCompileEnabled(true);
      sd.setDspNativeAutoCompileEnabled(true);
      final Map<String, INDArray> placeholders = call.placeholders(logitType, labelType, lengthType);
      final Map<String, INDArray> actual = lane.executeInLane(sd, () -> sd.output(placeholders, OUT), context);
      KernelCatalogComparison.assertLaneMatchesNative(lane, Collections.singletonList(row), context, expected,
          actual.get(OUT));
      lane.assertEmittedInLane(sd.dsp(), row, DspDiagnostics.getJsonReport(), context);
    } finally {
      restoreEnvironment.run();
      InferenceSession.setDynamicShapePlanEnabled(previousDsp);
    }
  }

  /** True when the lane's only reason not to take the cell is the approximate-transcendental permission. */
  private static boolean declinedForPermission(LaneUnderTest lane, String row, DataType dtype) {
    return !lane.takes(row, dtype) && lane.coverageCause(row, dtype).contains(PERMISSION_DECLINE);
  }

  /**
   * The typed causes a lane states when a dtype is not one its arithmetic can carry (RouteVerdict.h RouteCause, the
   * type-contract, device and supply-precision tokens): a cell declined for one of these runs native by a documented
   * type fact. Any other decline of a serving lane's cell (no program, an unreached primitive, an emission defect,
   * an unclassified prose cause) is a defect.
   */
  private static final List<String> TYPE_FACT_CAUSES = Arrays.asList("SUPPLY_PRECISION", "PRIMITIVE_DTYPE",
      "PRIMITIVE_DEVICE", "DTYPE_DOMAIN", "CENTRAL_COMPUTE_TYPE", "LANE_COMPUTE_TYPE", "LANE_TABLE_WIDEN",
      "LANE_TABLE_NARROW", "LANE_ROUNDING_HELD_WIDE", "CONVOLUTION_DTYPE", "DEVICE_LIMIT", "LIBRARY_LIMIT");

  /** True when the lane does not take the cell and its stated cause is a typed type fact (TYPE_FACT_CAUSES). */
  private static boolean declinedForATypeFact(LaneUnderTest lane, String row, DataType dtype) {
    if (lane.takes(row, dtype)) return false;
    final String cause = lane.coverageCause(row, dtype);
    for (String token : TYPE_FACT_CAUSES) {
      if (cause.startsWith(token)) return true;
    }
    return false;
  }

  /**
   * Every dtype of {@link #FLOATS} is required of every serving lane: it is taken, or declined either for the
   * approximate-transcendental permission or with a typed type-fact cause (then the call runs native and the case is
   * skipped with that cause). A decline for any other reason fails, so a lane cannot silently drop HALF, BFLOAT16 or
   * DOUBLE.
   */
  private static void requireTaken(LaneUnderTest lane, String row, DataType dtype) {
    lane.requireRunnable();
    final boolean taken = lane.takes(row, dtype);
    final String why = lane + "/" + row + "/" + dtype + ": " + lane.coverageVerdict(row, dtype) + " "
        + lane.coverageCause(row, dtype);
    assertTrue(taken || declinedForPermission(lane, row, dtype) || declinedForATypeFact(lane, row, dtype),
        why + " -- a cell of this row must be served by the lane's central lattice program, or declined with the "
            + "permission or a typed type-fact cause");
    assumeTrue(taken, why);
  }

  // ------------------------------------------------------------------------------------------------------------
  // The program-primitive table: the CTC kind is declared, not delegation-only
  // ------------------------------------------------------------------------------------------------------------

  /**
   * ProgramPrimitives.cpp states the CTC kind on both presentations (its old entry was undeclared: a delegation-only
   * kind, every dispatch declined). Both entries are declared with the tokens the carried programs ask, and each says
   * which lane fact lifts or requires it.
   */
  @Test
  void ctcKindIsDeclaredOnBothPresentations() {
    final String report = Nd4j.getNativeOps().kernelSpecPrimitiveDeclarationReport();
    assertTrue(report != null && !report.isEmpty(), "kernelSpecPrimitiveDeclarationReport() returned nothing");
    assertFalse(Pattern.compile("^PROGRAM_PRIMITIVES CTC (WHOLE|POSITION) UNDECLARED:", Pattern.MULTILINE)
        .matcher(report).find(), "the CTC kind is still undeclared on a presentation (delegation-only)");
    final Matcher declared = Pattern.compile(
        "^PROGRAM_PRIMITIVES CTC (WHOLE|POSITION) DECLARED BASE (\\S+) EXPR (\\S+) MONOIDS (\\S+)$",
        Pattern.MULTILINE).matcher(report);
    final Map<String, Set<String>> tokens = new HashMap<>();
    while (declared.find()) tokens.put(declared.group(1), new HashSet<>(Arrays.asList(declared.group(2).split(","))));
    assertEquals(WHOLE_TOKENS, tokens.get("WHOLE"), "CTC WHOLE tokens");
    assertEquals(STREAMED_TOKENS, tokens.get("POSITION"), "CTC POSITION tokens");
    assertTrue(Pattern.compile("^PROGRAM_PRIMITIVES_LANE CTC WHOLE DECLINES YES LIFTED_BY "
            + "LANE_TENSORIZED_CARRIED_REGION REQUIRES - UNDECLARED_FOR -$", Pattern.MULTILINE).matcher(report).find(),
        "CTC WHOLE must decline by presentation and be lifted by the tensorized carried region");
    assertTrue(Pattern.compile("^PROGRAM_PRIMITIVES_LANE CTC POSITION DECLINES NO LIFTED_BY - REQUIRES "
            + "LANE_INDEX_BRIDGE UNDECLARED_FOR -$", Pattern.MULTILINE).matcher(report).find(),
        "CTC POSITION must require the exact index bridge");
  }

  // ------------------------------------------------------------------------------------------------------------
  // Census: which lane serves the lattice, which declines it and why
  // ------------------------------------------------------------------------------------------------------------

  static Stream<Arguments> servingCensusCases() {
    final List<Arguments> out = new ArrayList<>();
    for (LaneUnderTest lane : SERVING_LANES) {
      for (String row : ROWS) out.add(Arguments.of(lane, row));
    }
    return out.stream();
  }

  private static final Pattern ENGINE_EVALUATOR_LINE =
      Pattern.compile("^ENGINE_TRANSCENDENTAL_EVALUATOR (\\S+) (\\S+)$", Pattern.MULTILINE);

  /** The transcendental evaluator the catalog inventory registers for {@code engine}, or "UNREGISTERED". */
  private static String transcendentalEvaluatorOf(String engine) {
    final Matcher m = ENGINE_EVALUATOR_LINE.matcher(TranscendentalUlp.inventoryReport());
    while (m.find()) {
      if (m.group(1).equals(engine)) return m.group(2);
    }
    return "UNREGISTERED";
  }

  /**
   * The CTC rows are body-less, so a lane that takes a cell is held to native bit for bit; the lattice chains ~10^3
   * exp / log / log1p per sample, which is only bit-exact under an EXACT transcendental evaluator (the lane's leaves
   * are native's libm). A serving lane whose evaluator is a target library (MLX_DEVICE, XLA_TPU, CUDA libdevice,
   * OpenVINO's) must decline its CTC cells (approximate-only there) until ADR-0179's correctly rounded leaves land,
   * instead of taking a cell the exact comparison then fails or skips. The verdict, cause and evaluator of every lane x
   * dtype cell is printed, so a run shows which lanes serve the lattice and under which evaluator.
   */
  @ParameterizedTest(name = "{0}-{1}")
  @MethodSource("servingCensusCases")
  void aTakenLatticeCellRunsUnderAnExactTranscendentalEvaluator(LaneUnderTest lane, String row) {
    lane.requireCatalog();
    final String evaluator = transcendentalEvaluatorOf(lane.coverageEngineName);
    final List<String> defects = new ArrayList<>();
    for (DataType dtype : FLOATS) {
      final boolean taken = lane.takes(row, dtype);
      System.out.println("CTC_LANE_CELL " + lane + " " + row + " " + dtype + " " + lane.coverageVerdict(row, dtype)
          + " evaluator=" + evaluator + " cause=" + lane.coverageCause(row, dtype));
      // On CUDA, CUDA_LIBDEVICE IS native CUDA's own transcendental evaluator (and allowed by 2026-11-28 Ruling C).
      final boolean allowedEvaluator = "EXACT".equals(evaluator)
          || (Nd4j.backends().isCudaAvailable() && "CUDA_LIBDEVICE".equals(evaluator));
      if (taken && !allowedEvaluator) {
        defects.add(lane + "/" + row + "/" + dtype + " is taken under the " + evaluator + " evaluator");
      }
    }
    assertTrue(defects.isEmpty(), "a lane with a non-EXACT exp/log/log1p evaluator must decline the CTC lattice "
        + "(approximate-only there) until ADR-0179's correctly rounded leaves land:\n" + String.join("\n", defects));
  }

  static Stream<Arguments> regionlessCensusCases() {
    final List<Arguments> out = new ArrayList<>();
    for (LaneUnderTest lane : REGIONLESS_LANES) {
      for (String row : ROWS) out.add(Arguments.of(lane, row));
    }
    return out.stream();
  }

  /**
   * A lane that carries a region for its presentation is never declined for lacking it, and its FLOAT cell is its own
   * compiled emission (a native decline would run the native op, the delegation-only behaviour this replaces).
   */
  @ParameterizedTest(name = "{0}-{1}")
  @MethodSource("servingCensusCases")
  void servingLaneAdmitsTheLattice(LaneUnderTest lane, String row) {
    lane.requireCatalog();
    for (DataType dtype : FLOATS) {
      final String cause = lane.coverageCause(row, dtype);
      assertFalse(cause.contains(NO_TENSORIZED_REGION),
          lane + "/" + row + "/" + dtype + " is declined for the missing tensorized region: " + cause);
      assertFalse(cause.contains(NO_INDEX_BRIDGE),
          lane + "/" + row + "/" + dtype + " is declined for the missing index bridge: " + cause);
    }
    // Every storage, not FLOAT alone: a cell is admitted, or declined for the permission or a typed type fact.
    for (DataType dtype : FLOATS) {
      assertTrue(lane.takes(row, dtype) || declinedForPermission(lane, row, dtype)
              || declinedForATypeFact(lane, row, dtype),
          lane + "/" + row + "/" + dtype + " must be CENTRAL_TYPED_ADMISSION or a typed decline, got "
              + lane.coverageVerdict(row, dtype) + ": " + lane.coverageCause(row, dtype));
    }
  }

  /** A whole-space lane without the tensorized carried region carries no lattice: no cell is an admission. */
  @ParameterizedTest(name = "{0}-{1}")
  @MethodSource("regionlessCensusCases")
  void laneWithoutARegionDeclinesTheLattice(LaneUnderTest lane, String row) {
    lane.requireCatalog();
    for (DataType dtype : FLOATS) {
      assertFalse(lane.takes(row, dtype),
          lane + "/" + row + "/" + dtype + " cannot be an admission: the lane carries no region for the lattice");
      assertFalse(lane.coverageCause(row, dtype).isEmpty(),
          lane + "/" + row + "/" + dtype + ": a decline names its cause");
    }
  }

  /**
   * The artifact-export lanes: registered on host artifacts for AOT export, executed only on their own device, so
   * they are held to admission here and kept out of {@link #SERVING_LANES} (whose tests execute in the lane).
   */
  private static final LaneUnderTest[] EXPORT_LANES = {LaneUnderTest.HEXAGON};

  static Stream<Arguments> exportLaneCensusCases() {
    final List<Arguments> out = new ArrayList<>();
    for (LaneUnderTest lane : EXPORT_LANES) {
      for (String row : ROWS) out.add(Arguments.of(lane, row));
    }
    return out.stream();
  }

  /**
   * HEXAGON re-registers CPU-MLIR's tables (HexagonLaneTables.cpp) and builds the same module with inline row loops
   * (HexagonIRBuilder.cpp, no parallel runtime), so the loss's repeated stage range (a RowGraph LOOP) is one scf.for
   * there exactly as on CPU-MLIR: the export lane admits the lattice as a serving lane does. A cell declined because
   * the lane runs no stage range (LaneTableTraits::stageLoops) is the defect this pins.
   */
  @ParameterizedTest(name = "{0}-{1}")
  @MethodSource("exportLaneCensusCases")
  void exportLaneAdmitsTheLattice(LaneUnderTest lane, String row) {
    servingLaneAdmitsTheLattice(lane, row);
  }

  // ------------------------------------------------------------------------------------------------------------
  // The reference lane: both presentations serve the rows, agree bit for bit, and equal native
  // ------------------------------------------------------------------------------------------------------------

  static Stream<Arguments> referenceCases() {
    final List<Arguments> out = new ArrayList<>();
    for (String row : ROWS) {
      for (DataType dtype : FLOATS) out.add(Arguments.of(row, dtype));
    }
    return out.stream();
  }

  /** The reference lane's verdict is empty only when its whole and streamed presentations both ran and agreed. */
  private static void assertReferenceLane(String row, DataType dtype, Call call, DataType labelType,
                                          DataType lengthType) {
    final String label = "reference:" + row + ":" + dtype + ":labels=" + labelType + ":lengths=" + lengthType + ":"
        + call.name + ":blank=" + call.blank;
    final INDArray expected = nativeOutput(row, call, dtype, labelType, lengthType);
    final DynamicCustomOp op = operation(row, call.operands(dtype, labelType, lengthType), call.blank);
    final OpContext context = KernelCatalogConstruction.eagerContextWithOutputs(op);
    try {
      final String verdict = Nd4j.getNativeOps().evaluateOpOnReferenceLane(null, op.opHash(), context.contextPointer());
      assertEquals("", verdict, label + ": the reference lane's presentations must both serve the row and agree bit "
          + "for bit, got: " + verdict);
      final List<INDArray> outputs = context.getOutputArrays();
      assertEquals(1, outputs.size(), label + ": output count");
      KernelCatalogComparison.assertBitExact(label, expected, outputs.get(0).dup());
    } finally {
      try {
        context.close();
      } catch (Exception e) {
        throw new RuntimeException("failed to close the reference-lane OpContext", e);
      }
    }
  }

  /**
   * Every family at several blanks on the reference lane's two presentations: the whole one through the provider's
   * gathers and functional loop-carried tensors, the streamed one through the per-invocation region. The gradient is
   * pre-filled with NaN, so a frame or class the lattice does not write cannot hide behind a zero.
   */
  @ParameterizedTest(name = "reference-{0}-{1}")
  @MethodSource("referenceCases")
  void referenceLaneMatchesNative(String row, DataType dtype) {
    int served = 0;
    for (Call call : referenceCalls(dtype)) {
      assertReferenceLane(row, dtype, call, DataType.INT32, DataType.INT32);
      served++;
    }
    assertTrue(served > 0, "no case ran");
  }

  static Stream<Arguments> indexTypeCases() {
    final List<Arguments> out = new ArrayList<>();
    for (String row : ROWS) {
      for (DataType labelType : new DataType[] {DataType.INT32, DataType.INT64}) {
        for (DataType lengthType : new DataType[] {DataType.INT32, DataType.INT64}) {
          out.add(Arguments.of(row, labelType, lengthType));
        }
      }
    }
    return out.stream();
  }

  /** Labels and both length arrays are read at their own index type, in every combination. */
  @ParameterizedTest(name = "reference-{0}-labels={1}-lengths={2}")
  @MethodSource("indexTypeCases")
  void referenceLaneReadsEachIndexTypeAtItsOwnType(String row, DataType labelType, DataType lengthType) {
    assertReferenceLane(row, DataType.FLOAT, mixed("mixed", 0, true, true, 2.0, 1), labelType, lengthType);
    assertReferenceLane(row, DataType.DOUBLE, repeated(3), labelType, lengthType);
  }

  // ------------------------------------------------------------------------------------------------------------
  // Compiled lanes: the same cases through a forced DSP plan, against native
  // ------------------------------------------------------------------------------------------------------------

  static Stream<Arguments> laneCases() {
    final List<Arguments> out = new ArrayList<>();
    for (LaneUnderTest lane : SERVING_LANES) {
      for (String row : ROWS) {
        for (DataType dtype : FLOATS) out.add(Arguments.of(lane, row, dtype));
      }
    }
    return out.stream();
  }

  /**
   * Every family (repeated labels, an infeasible sample, variable and clamped lengths, empty samples, one frame, two
   * classes, raw logits, zero-probability logits and, at FLOAT / DOUBLE, a stage-crossing sequence) through the lane's
   * compiled lattice, bit-exact against native, and the lane's own emission proved per call.
   */
  @ParameterizedTest(name = "{0}-{1}-{2}")
  @MethodSource("laneCases")
  void compiledLaneMatchesNative(LaneUnderTest lane, String row, DataType dtype) {
    requireTaken(lane, row, dtype);
    int ran = 0;
    for (Call call : laneCalls(dtype)) {
      runInLane(lane, row, call, dtype, DataType.INT32, DataType.INT32);
      ran++;
    }
    assertTrue(ran > 0, "no case ran");
  }

  /**
   * The frame counts one plan serves in {@link #onePlanServesEveryFrameCount}: two to finish the symbolic-shape warmup
   * with the frame axis seen to vary, then two more that the range-based segment key no longer tells apart, then one
   * already compiled.
   */
  private static final int[] PLAN_FRAME_COUNTS = {5, 7, 9, 11, 7};

  /** One sample of {@code frames} frames, five classes, three labels: batch 1, so the logits' leading stride is a
   *  singleton's and the frame count reaches a compiled program only through the extents it bakes. */
  private static Call oneSampleCall(int frames) {
    final int classes = 5;
    final int maxLabels = 3;
    final long blank = 0;
    final long[] labelLengths = {3};
    final Random rng = new Random(SEED + 31 + frames);
    return new Call("frames=" + frames, 1, frames, classes, maxLabels, blank,
        logits(rng, 1, frames, classes, 3.0, true),
        randomLabels(rng, 1, maxLabels, nonBlankClasses(classes, blank), labelLengths), labelLengths,
        new long[] {frames});
  }

  static Stream<Arguments> planFrameCountCases() {
    final List<Arguments> out = new ArrayList<>();
    for (LaneUnderTest lane : SERVING_LANES) out.add(Arguments.of(lane));
    return out.stream();
  }

  /**
   * One plan, five frame counts: the loss's frame loop runs T - 1 rounds (a stage loop on a lane that repeats a stage
   * range), its rows and scratch are sized by T, and with batch 1 nothing else in the call names T. Each call must be
   * native's own bits, so a compiled program, launch list or cache entry built for one frame count and served for
   * another fails here.
   */
  @ParameterizedTest(name = "{0}")
  @MethodSource("planFrameCountCases")
  void onePlanServesEveryFrameCount(LaneUnderTest lane) {
    requireTaken(lane, LOSS, DataType.FLOAT);
    final Call first = oneSampleCall(PLAN_FRAME_COUNTS[0]);
    final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
    final Runnable restoreEnvironment = lane.applyEnvironment();
    try (SameDiff sd = SameDiff.create();
         DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
             DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT | DspDiagnostics.FALLBACK
                 | DspDiagnostics.GRAPH_REPLAY)) {
      InferenceSession.setDynamicShapePlanEnabled(true);
      DspDiagnostics.clear();
      DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);
      final SDVariable labels = sd.placeHolder("labels", DataType.INT32, 1, first.maxLabels);
      final SDVariable logits = sd.placeHolder("logits", DataType.FLOAT, 1, -1, first.classes);
      final SDVariable labelLengths = sd.placeHolder("labelLengths", DataType.INT32, 1);
      final SDVariable inputLengths = sd.placeHolder("inputLengths", DataType.INT32, 1);
      final SDVariable out = new CtcLoss(sd, labels, logits, labelLengths, inputLengths, first.blank).outputVariable();
      sd.updateVariableNameAndReference(out, OUT);
      sd.setGraphExecutionMode(lane.mode);
      sd.setDspAutoCompileEnabled(true);
      sd.setDspNativeAutoCompileEnabled(true);
      for (int frames : PLAN_FRAME_COUNTS) {
        final Call call = oneSampleCall(frames);
        final String context = lane + ":" + LOSS + ":FLOAT:one plan:" + call.name;
        final INDArray expected = nativeOutput(LOSS, call, DataType.FLOAT, DataType.INT32, DataType.INT32);
        final Map<String, INDArray> placeholders = call.placeholders(DataType.FLOAT, DataType.INT32, DataType.INT32);
        final Map<String, INDArray> actual = lane.executeInLane(sd, () -> sd.output(placeholders, OUT), context);
        KernelCatalogComparison.assertLaneMatchesNative(lane, Collections.singletonList(LOSS), context, expected,
            actual.get(OUT));
      }
      lane.assertEmittedInLane(sd.dsp(), LOSS, DspDiagnostics.getJsonReport(), lane + ":" + LOSS + ":one plan");
    } finally {
      restoreEnvironment.run();
      InferenceSession.setDynamicShapePlanEnabled(previousDsp);
    }
  }

  static Stream<Arguments> blankCases() {
    final List<Arguments> out = new ArrayList<>();
    for (LaneUnderTest lane : SERVING_LANES) {
      for (String row : ROWS) {
        // 0, a middle class, the last class, -1 (the last class), K (the last class: was an out-of-bounds read) and
        // far past K, on the five-class mixed call
        // and 2^32 + 3: its low 32 bits are 3, a valid class, but the op's argument is 64-bit and the one blank rule
        // runs on the full value, so it is out of range and selects the last class (native used to narrow first)
        for (long blank : new long[] {0, 2, 4, -1, 5, 12, 4294967299L}) out.add(Arguments.of(lane, row, blank));
      }
    }
    return out.stream();
  }

  /** The one blank rule against the class count, on every serving lane (FLOAT). */
  @ParameterizedTest(name = "{0}-{1}-blank={2}")
  @MethodSource("blankCases")
  void compiledLaneFollowsTheOneBlankRule(LaneUnderTest lane, String row, long blank) {
    requireTaken(lane, row, DataType.FLOAT);
    runInLane(lane, row, mixed("mixed", blank, true, true, 2.0, 1), DataType.FLOAT, DataType.INT32, DataType.INT32);
  }

  static Stream<Arguments> laneIndexTypeCases() {
    final List<Arguments> out = new ArrayList<>();
    for (LaneUnderTest lane : SERVING_LANES) {
      for (String row : ROWS) {
        for (DataType labelType : new DataType[] {DataType.INT32, DataType.INT64}) {
          for (DataType lengthType : new DataType[] {DataType.INT32, DataType.INT64}) {
            out.add(Arguments.of(lane, row, labelType, lengthType));
          }
        }
      }
    }
    return out.stream();
  }

  /** Labels and both length arrays at INT32 and INT64 in every combination, each read at its own type. */
  @ParameterizedTest(name = "{0}-{1}-labels={2}-lengths={3}")
  @MethodSource("laneIndexTypeCases")
  void compiledLaneReadsEachIndexTypeAtItsOwnType(LaneUnderTest lane, String row, DataType labelType,
                                                  DataType lengthType) {
    requireTaken(lane, row, DataType.FLOAT);
    runInLane(lane, row, mixed("mixed", 0, true, true, 2.0, 1), DataType.FLOAT, labelType, lengthType);
    runInLane(lane, row, repeated(3), DataType.FLOAT, labelType, lengthType);
  }

  // ------------------------------------------------------------------------------------------------------------
  // Reduction modes: the loss vector consumed through none / sum / mean in one compiled plan
  // ------------------------------------------------------------------------------------------------------------

  static Stream<Arguments> reductionCases() {
    final List<Arguments> out = new ArrayList<>();
    for (LaneUnderTest lane : SERVING_LANES) {
      for (DataType dtype : new DataType[] {DataType.FLOAT, DataType.DOUBLE}) {
        for (boolean withEmpty : new boolean[] {false, true}) out.add(Arguments.of(lane, dtype, withEmpty));
      }
    }
    return out.stream();
  }

  private static SameDiff buildReduced(Call call, DataType logitType, DataType labelType, DataType lengthType) {
    final SameDiff sd = SameDiff.create();
    final SDVariable labels = sd.placeHolder("labels", labelType, call.batch, call.maxLabels);
    final SDVariable logits = sd.placeHolder("logits", logitType, call.batch, call.frames, call.classes);
    final SDVariable labelLengths = sd.placeHolder("labelLengths", lengthType, call.batch);
    final SDVariable inputLengths = sd.placeHolder("inputLengths", lengthType, call.batch);
    // The op class, not SDLoss: SDLoss.ctcLoss takes an int blank, and a call's blank is the op's full 64-bit argument.
    final SDVariable loss = new CtcLoss(sd, labels, logits, labelLengths, inputLengths, call.blank).outputVariable();
    sd.updateVariableNameAndReference(loss, "loss");
    sd.updateVariableNameAndReference(loss.sum(0), "sum");
    sd.updateVariableNameAndReference(loss.mean(0), "mean");
    return sd;
  }

  /**
   * The per-sample loss ("none") and its sum and mean, requested together from one compiled plan, against the same
   * graph run op by op on native with DSP compilation disabled. The reductions are separate rows; their declared bound
   * on the lane (when the catalog states one) applies to them as to the loss. With an empty sample the loss vector
   * holds -infinity, which both reductions must carry through unchanged.
   */
  @ParameterizedTest(name = "{0}-{1}-empty={2}")
  @MethodSource("reductionCases")
  void compiledLaneReductionModesMatchNative(LaneUnderTest lane, DataType dtype, boolean withEmpty) {
    requireTaken(lane, LOSS, dtype);
    final Call call = mixed("reduced", 0, withEmpty, true, 2.0, 31);
    final String context = lane + ":reduction:" + dtype + ":empty=" + withEmpty;
    final String[] names = {"loss", "sum", "mean"};
    final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
    final Runnable restoreEnvironment = lane.applyEnvironment();
    try (SameDiff reference = buildReduced(call, dtype, DataType.INT32, DataType.INT32);
         SameDiff sd = buildReduced(call, dtype, DataType.INT32, DataType.INT32);
         DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
             DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT | DspDiagnostics.FALLBACK
                 | DspDiagnostics.GRAPH_REPLAY)) {
      // Eager, auto-compile-disabled ground truth: the op-by-op native path, never another DSP lane.
      reference.setDspAutoCompileEnabled(false);
      reference.setDspNativeAutoCompileEnabled(false);
      final Map<String, INDArray> expected =
          reference.output(call.placeholders(dtype, DataType.INT32, DataType.INT32), names);

      InferenceSession.setDynamicShapePlanEnabled(true);
      DspDiagnostics.clear();
      DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);
      sd.setGraphExecutionMode(lane.mode);
      sd.setDspAutoCompileEnabled(true);
      sd.setDspNativeAutoCompileEnabled(true);
      final Map<String, INDArray> placeholders = call.placeholders(dtype, DataType.INT32, DataType.INT32);
      final Map<String, INDArray> actual = lane.executeInLane(sd, () -> sd.output(placeholders, names), context);
      KernelCatalogComparison.assertLaneMatchesNative(lane, Collections.singletonList(LOSS), context + ":loss",
          expected.get("loss"), actual.get("loss"));
      KernelCatalogComparison.assertLaneMatchesNative(lane, Arrays.asList(LOSS, "reduce_sum"), context + ":sum",
          expected.get("sum"), actual.get("sum"));
      KernelCatalogComparison.assertLaneMatchesNative(lane, Arrays.asList(LOSS, "reduce_mean"), context + ":mean",
          expected.get("mean"), actual.get("mean"));
      lane.assertEmittedInLane(sd.dsp(), LOSS, DspDiagnostics.getJsonReport(), context);
    } finally {
      restoreEnvironment.run();
      InferenceSession.setDynamicShapePlanEnabled(previousDsp);
    }
  }
}
