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

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.TreeMap;
import java.util.TreeSet;
import java.util.concurrent.ConcurrentHashMap;
import java.util.function.BiFunction;
import java.util.function.Supplier;
import java.util.stream.Stream;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogConstruction.BuildRow;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogConstruction.CatalogRow;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogConstruction.MatmulRow;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogConstruction.SampleArgs;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogConstruction.ScalarRow;
import org.eclipse.deeplearning4j.nd4j.backends.PjrtCpuOracle;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.functions.DifferentialFunction;
import org.nd4j.autodiff.samediff.SDIndex;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.BaseIndexAccumulation;
import org.nd4j.linalg.api.ops.BaseOp;
import org.nd4j.linalg.api.ops.BaseReduceOp;
import org.nd4j.linalg.api.ops.CustomOp;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.Op;
import org.nd4j.linalg.api.ops.ScalarOp;
import org.nd4j.linalg.api.ops.contract.KernelSpecContract;
import org.nd4j.linalg.api.ops.custom.Tri;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.api.ops.random.custom.DistributionUniform;
import org.nd4j.linalg.api.ops.impl.audio.AWeighting;
import org.nd4j.linalg.api.ops.impl.image.AffineGrid;
import org.nd4j.linalg.api.ops.impl.image.GridSample;
import org.nd4j.linalg.api.ops.impl.indexaccum.FirstIndex;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.LocalResponseNormalizationConfig;
import org.nd4j.linalg.api.ops.impl.loss.DistillationKLLoss;
import org.nd4j.linalg.api.ops.impl.loss.bp.DistillationKLLossBp;
import org.nd4j.linalg.api.ops.impl.shape.OnesAs;
import org.nd4j.linalg.api.ops.impl.transforms.custom.CReLU;
import org.nd4j.linalg.api.ops.impl.transforms.custom.CReluBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.CyclicRShiftBits;
import org.nd4j.linalg.api.ops.impl.transforms.custom.CyclicShiftBits;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedLayerNormBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LayerNormBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MatrixDiagPart;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.FModOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.RemainderOp;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Rint;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.INDArrayIndex;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.linalg.indexing.conditions.Conditions;
import org.opentest4j.AssertionFailedError;

/**
 * One direct, value-asserting test per KernelExpr/TensorOp primitive, on native and on every lane.
 *
 * <p>Every case is a table row: the primitive, the smallest op whose body reaches that primitive,
 * its inputs at one storage dtype, and the exact expected output (signed zero, NaN and infinity
 * included). Where the math has a closed form the expectation is hand-written and every lane,
 * native included, must produce it. Where it has none (the special functions, the RNG, values
 * rounded through a narrow storage) the row is native-defined: native is the baseline, its output
 * must reproduce run to run, and every lane must match it bit for bit. A case runs:
 * <ul>
 *   <li>on {@code native} (DSP off, helpers off): the native kernel itself;</li>
 *   <li>on every {@link LaneUnderTest} the loaded artifact provides, with the lane forced, its
 *       values asserted on every call and, once the lane's own compiled segment has demonstrably
 *       executed ({@link DspPlanCompilation#executeUntilLaneExecuted}), on that lane-executed
 *       call. A lane that does not emit the op skips with the lane's own audit reason, after the
 *       plan's (native) values were still asserted -- it is never a silent pass.</li>
 * </ul>
 * Case names are {@code <lane>/<EXPR|TENSOR>/<primitive>/<dtype>/<op>}, the shape
 * {@code tools/coverage/op_coverage.py} attributes to a primitive. Beyond one row per primitive,
 * the same runner holds every lane to native across lengths that cross each fold/tile boundary
 * ({@code SIZE}), float math over integer storage ({@code PROMOTE}), IEEE and wraparound edge
 * values ({@code EDGE}), transcendentals across a sampler's argument range ({@code RANGE}),
 * 64-bit values no double holds, compared bit for bit ({@code WIDE}),
 * every storage-type conversion pair ({@code CONVERT}), F-order and view
 * operands ({@code LAYOUT}), rank-0/rank-5/empty/broadcast shapes ({@code SHAPE}) and mixed operand
 * types ({@code MIXED}); {@link #nativeSpecialFunctionsMatchKnownValues} holds native itself to
 * known closed forms where its output is otherwise the reference.
 */
public class KernelPrimitiveValueTest {

  private static final String NATIVE = "native";
  private static final double NAN = Double.NaN;
  private static final double INF = Double.POSITIVE_INFINITY;
  private static final double NZ = -0.0;

  private static final DataType[] FLOATS = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16};
  private static final DataType[] SIGNED = {DataType.BYTE, DataType.SHORT, DataType.INT, DataType.LONG};
  private static final DataType[] UNSIGNED = {DataType.UBYTE, DataType.UINT16, DataType.UINT32, DataType.UINT64};
  private static final DataType[] INTEGERS = concat(SIGNED, UNSIGNED);
  private static final long SEED = 12345;

  /** Native's output for each native-defined row, computed once and held to every lane. */
  private static final Map<String, double[]> NATIVE_VALUES = new ConcurrentHashMap<>();
  /** Native's output dtype for each row whose output dtype is native's own. */
  private static final Map<String, DataType> NATIVE_TYPES = new ConcurrentHashMap<>();
  /** Native's exact integer output bits for each native-defined row with an integer output. */
  private static final Map<String, long[]> NATIVE_LONGS = new ConcurrentHashMap<>();

  /**
   * A JVM whose only backend is nd4j-tpu and which has no PJRT execution target (no TPU, no PJRT CPU oracle plugin)
   * cannot initialize Nd4j at all: the class skips with the reason and the way to provide a target (ADR 0072)
   * instead of erroring in every case. A JVM with any other backend is untouched.
   */
  @BeforeAll
  static void requireInitializableBackend() {
    PjrtCpuOracle.assumeNd4jCanInitialize();
  }

  /**
   * The KernelSpec row a case's built graph resolves to, for each {@link Case#op} label that is NOT
   * itself a registered row name or alias. {@code Case.op} is a free-text display label; the census
   * ({@code KernelSpecContract.coverage}) and {@link LaneUnderTest#takes} look a cell up by the exact
   * registered row name (KernelSpecContract.java:174,324; KernelSpec.cpp byName is exact-string), so
   * a label that is not a row must be keyed here by the row the graph really resolves to. A label
   * absent from this map is its own row (it already equals a registered row name or alias).
   *
   * <p>How a slot reaches a row: a {@code CustomOp} resolves through its opName's descriptor hash
   * ({@code resolveKernelSpec}, KernelExprEmitter.cpp:673); a legacy (non-CustomOp) Java op is
   * classified to a {@code (legacyOpType, opNum)} tuple (DynamicShapePlanCompiler.java:825-900,
   * LegacyOpIdentity.java:84-155) and resolves ONLY through that tuple
   * (KernelExprEmitter.cpp:662-671 -> KernelSpecRegistry::findLegacy, KernelSpec.cpp:2892). A legacy
   * row is named {@code "<family>/<functor>"} (legacyRow, KernelSpecOpTable.cpp:432-434;
   * fusedMemberLegacySpec, KernelSpecFusedMembers.cpp:74-79). Each label below is used by graphs of
   * one op only (every table row carrying it builds the same Java op), so a label-keyed map is exact.
   *
   * <ul>
   *   <li>{@code fmod}: {@code FModOp} is a BaseTransformSameOp, opNum 15 (FModOp.java:64-66), built
   *       with two inputs, so it is the PAIRWISE_TRANSFORM tuple (DynamicShapePlanCompiler.java:829-840);
   *       legacy_ops.h:188 {@code (15, FMod)}; row KernelSpecOpTable.cpp:6648.</li>
   *   <li>{@code remainder}: {@code RemainderOp} is a BaseTransformAnyOp, opNum 14 (RemainderOp.java:67),
   *       two inputs, so PAIRWISE_TRANSFORM (DynamicShapePlanCompiler.java:844-853); legacy_ops.h:188
   *       {@code (14, Remainder)}; row KernelSpecOpTable.cpp:6651.</li>
   *   <li>{@code floor}: {@code Floor} is a BaseTransformSameOp, opNum 18 (Floor.java:51-52), one input,
   *       so TRANSFORM_SAME; legacy_ops.h:60 {@code (18, Floor)}; row KernelSpecFusedMembers.cpp:276
   *       (the "Floor" row of KernelSpecOpTable.cpp:5381 carries no legacy tuple, so a legacy slot never
   *       resolves to it).</li>
   *   <li>{@code square}: {@code Square} is a BaseTransformSameOp, opNum 12 (Square.java:53-60), one input,
   *       so TRANSFORM_SAME; legacy_ops.h:60 {@code (12, Square)}; row KernelSpecFusedMembers.cpp:261, x * x
   *       with an integer signature (bound as "transform_same/Square" at :491). The "square" declarable of
   *       KernelSpecOpTable.cpp:7294 is pow(x, 2.0), a FLOAT-scoped POW on integer storage, and carries no legacy
   *       tuple, so a legacy slot never resolves to it.</li>
   *   <li>{@code log1p}: {@code Log1p} is a BaseTransformStrictOp, opNum 44 (Log1p.java:53), so
   *       TRANSFORM_STRICT; legacy_ops.h:78 {@code (44, Log1p)}; row KernelSpecFusedMembers.cpp:225
   *       (bound as "transform_strict/Log1p" at :502; the "Log1p" row of KernelSpecOpTable.cpp:5374
   *       carries no legacy tuple).</li>
   *   <li>{@code atan2}: {@code ATan2} is a CustomOp (BaseDynamicTransformOp) whose opName is
   *       {@code tf_atan2} (ATan2.java:65), so it resolves by descriptor hash to the {@code tf_atan2}
   *       row, KernelSpecFusedMembers.cpp:322 (the legacy {@code scalar/Atan2} and {@code broadcast/Atan2}
   *       rows, KernelSpecOpTable.cpp:6032,7127, are reached only by legacy Atan2 ops, which
   *       {@code sd.math().atan2} (SDMath.java:466-469) does not build).</li>
   *   <li>{@code where}: {@code sd.where(x, y, cond)} builds {@code Where}, a DynamicCustomOp whose opName
   *       is {@code Where} (Where.java:83-85; SDBaseOps.java:6400), three inputs; row
   *       KernelSpecOpTable.cpp:5237 (the {@code select} row, :5258, is a different declarable).</li>
   *   <li>{@code random_uniform}: {@code sd.random().uniform(min, max, dtype, shape)} builds
   *       {@code UniformDistribution} (SDRandom.java:342-344), a BaseRandomOp, not a CustomOp, opNum 0
   *       (UniformDistribution.java:97), so LEGACY_RANDOM (DynamicShapePlanCompiler.java:897-899);
   *       legacy_ops.h:143 {@code (0, UniformDistribution)}; row KernelSpecOpTable.cpp:4134
   *       (legacyRandomRow, :449-450). The {@code randomuniform} row (:2367) is the custom
   *       {@code DistributionUniform} op (DistributionUniform.java:100), which this graph does not build.</li>
   *   <li>{@code first_index}: {@code FirstIndex} is a BaseIndexAccumulation, opNum 4 (FirstIndex.java:83),
   *       so INDEX_REDUCE (DynamicShapePlanCompiler.java:887-889); legacy_ops.h:196 {@code (4, FirstIndex)};
   *       row KernelSpecOpTable.cpp:7450-7453.</li>
   * </ul>
   */
  private static final Map<String, String> ROW_OF_LABEL = rowOfLabel();

  private static Map<String, String> rowOfLabel() {
    Map<String, String> rows = new HashMap<>();
    rows.put("fmod", "pairwise/FMod");
    rows.put("remainder", "pairwise/Remainder");
    rows.put("floor", "transform_same/Floor");
    rows.put("square", "transform_same/Square");
    rows.put("log1p", "transform_strict/Log1p");
    rows.put("atan2", "tf_atan2");
    rows.put("where", "Where");
    rows.put("random_uniform", "random/UniformDistribution");
    rows.put("random_bernoulli", "random/BernoulliDistribution");
    rows.put("first_index", "indexreduce/FirstIndex");
    rows.put("range_args", "range");
    return Collections.unmodifiableMap(rows);
  }

  /** How a row's operands are laid out in memory; the logical values are the same for every layout. */
  private enum Layout {
    /** Dense C order. */
    C(""),
    /** Dense F order. */
    F(".forder"),
    /** Every other element of the last axis of a buffer twice as wide (a stepped view). */
    STEPPED(".stepped"),
    /** A view starting past the head of its buffer (a non-zero offset). */
    OFFSET(".offset");

    final String suffix;

    Layout(String suffix) {
      this.suffix = suffix;
    }
  }

  /**
   * One table row at one storage dtype; {@code expected == null} marks a native-defined row, and
   * {@code outputType == null} a row whose output dtype is native's own. Package-private (not
   * {@code private}) so {@link KernelLaneCoverageRuntimeInvariantTest} can read {@code op}/{@code
   * dtype} off the same table {@link #casesForCoverageInvariant} exposes, instead of a second,
   * parallel case table.
   */
  static final class Case {
    final String family;
    final String primitive;
    final String op;
    final DataType dtype;
    final DataType[] inputTypes;
    final long[][] shapes;
    final double[][] inputs;
    final DataType outputType;
    final double[] expected;
    final BiFunction<SameDiff, SDVariable[], SDVariable> build;
    final Layout layout;
    /**
     * Exact 64-bit operand values (two's-complement bits, UINT64 included) where a double cannot
     * hold them; {@code inputs} then carries their nearest doubles for display only.
     */
    final long[][] exactInputs;
    /**
     * The KernelSpec row of the member that feeds this row's op inside the same segment
     * ({@link #fusedChainRows}); null for a one-member row. A lane admits a chain member by member,
     * so the producer has its own coverage cell, at this row's dtype.
     */
    final String producer;

    Case(String family, String primitive, String op, DataType dtype, DataType[] inputTypes, long[][] shapes,
         double[][] inputs, DataType outputType, double[] expected,
         BiFunction<SameDiff, SDVariable[], SDVariable> build) {
      this(family, primitive, op, dtype, inputTypes, shapes, inputs, outputType, expected, build, Layout.C);
    }

    Case(String family, String primitive, String op, DataType dtype, DataType[] inputTypes, long[][] shapes,
         double[][] inputs, DataType outputType, double[] expected,
         BiFunction<SameDiff, SDVariable[], SDVariable> build, Layout layout) {
      this(family, primitive, op, dtype, inputTypes, shapes, inputs, outputType, expected, build, layout, null);
    }

    Case(String family, String primitive, String op, DataType dtype, DataType[] inputTypes, long[][] shapes,
         double[][] inputs, DataType outputType, double[] expected,
         BiFunction<SameDiff, SDVariable[], SDVariable> build, Layout layout, long[][] exactInputs) {
      this(family, primitive, op, dtype, inputTypes, shapes, inputs, outputType, expected, build, layout, exactInputs,
          null);
    }

    private Case(String family, String primitive, String op, DataType dtype, DataType[] inputTypes, long[][] shapes,
                 double[][] inputs, DataType outputType, double[] expected,
                 BiFunction<SameDiff, SDVariable[], SDVariable> build, Layout layout, long[][] exactInputs,
                 String producer) {
      this.producer = producer;
      this.exactInputs = exactInputs;
      this.family = family;
      this.primitive = primitive;
      this.op = op;
      this.dtype = dtype;
      this.inputTypes = inputTypes;
      this.shapes = shapes;
      this.inputs = inputs;
      this.outputType = outputType;
      this.expected = expected;
      this.build = build;
      this.layout = layout;
    }

    /** The same row with dense C-order operands: the reference every other layout is held to. */
    Case contiguous() {
      return layout == Layout.C ? this
          : new Case(family, primitive, op, dtype, inputTypes, shapes, inputs, outputType, expected, build, Layout.C,
              exactInputs, producer);
    }

    /** The same row, fed by {@code producerRow} inside its segment ({@link #producer}). */
    Case after(String producerRow) {
      return new Case(family, primitive, op, dtype, inputTypes, shapes, inputs, outputType, expected, build, layout,
          exactInputs, producerRow);
    }

    /**
     * The same row with every operand's values in reverse order at the same shapes, native-defined
     * (its own label, so its native expectation is its own); null when no operand has two values.
     */
    Case reversed() {
      boolean differs = false;
      double[][] in = new double[inputs.length][];
      for (int i = 0; i < inputs.length; i++) {
        in[i] = reverseOf(inputs[i]);
        differs |= inputs[i].length > 1;
      }
      if (!differs) return null;
      long[][] exact = null;
      if (exactInputs != null) {
        exact = new long[exactInputs.length][];
        for (int i = 0; i < exactInputs.length; i++) exact[i] = exactInputs[i] == null ? null : reverseOf(exactInputs[i]);
      }
      return new Case(family, primitive + "~reversed", op, dtype, inputTypes, shapes, in, outputType, null, build,
          layout, exact, producer);
    }

    /**
     * A chain whose producer is the CONTRACT stage ({@link #fusedChainRows}' CONTRACT.MAP, and its
     * {@link #reversed()} twin): {@code matmul(in0, in1)} then one add of the row vector
     * {@code in2}. Its value carries the GEMM's K products, although the row's op is the add.
     */
    boolean contractsThenAdds() {
      return "matmul".equals(producer) && "add".equals(op);
    }

    /**
     * The registered KernelSpec row this case's built graph resolves to: {@link #op} is only a display
     * label, and equals the row unless {@link #ROW_OF_LABEL} names the row for it. Every census,
     * {@link LaneUnderTest#takes} and planner lookup keys on this, never on the label.
     */
    String row() {
      return ROW_OF_LABEL.getOrDefault(op, op);
    }

    /** The KernelSpec rows this row's segment holds: its {@link #producer}, when it has one, then its row. */
    List<String> memberRows() {
      return producer == null ? Collections.singletonList(row()) : Arrays.asList(producer, row());
    }

    String dtypeLabel() {
      String out = outputType == null ? ".native"
          : outputType == dtype || outputType == DataType.BOOL ? "" : "to" + LaneUnderTest.coverageDtypeCode(outputType);
      return LaneUnderTest.coverageDtypeCode(dtype) + out + layout.suffix;
    }

    String label(String lane) {
      return lane + "/" + family + "/" + primitive + "/" + dtypeLabel() + "/" + op;
    }

    /**
     * {@link #label} plus the row's own data. Two rows can share a label (e.g. "add" tabulated once
     * over every integer storage and again, with different numbers, over signed storages only), and
     * {@link #reversed()} drops its explicit {@code expected} so the lookup falls back to a
     * label-keyed native cache; without the data in the key, the second row to populate that cache
     * would silently inherit the first row's native output instead of its own.
     */
    String cacheKey(String lane) {
      return label(lane) + "#" + Arrays.deepHashCode(inputs) + "#" + Arrays.deepHashCode(exactInputs)
          + "#" + Arrays.deepHashCode(shapes);
    }
  }

  // ── The table ─────────────────────────────────────────────────────────────

  private static List<Case> cases() {
    List<Case> c = new ArrayList<>();

    // ADD / SUB / MUL / DIV / NEG / ABS -- float storage, IEEE specials included.
    elementwise(c, "add", "add", FLOATS,
        new double[][] {{1, -2, 0.5, NZ, 3, INF, -INF, NAN}, {2, 2, 0.25, NZ, -3, 1, -INF, 1}},
        new double[] {3, 0, 0.75, NZ, 0, INF, -INF, NAN}, (sd, x) -> sd.math().add(x[0], x[1]));
    elementwise(c, "sub", "subtract", FLOATS,
        new double[][] {{5, -2, 0.5, 0, INF, 1, NZ, NAN}, {3, 2, 0.25, 0, INF, -1, 0, 1}},
        new double[] {2, -4, 0.25, 0, NAN, 2, NZ, NAN}, (sd, x) -> sd.math().sub(x[0], x[1]));
    elementwise(c, "mul", "multiply", FLOATS,
        new double[][] {{2, -3, 0.5, NZ, INF, 0, 1.5, NAN}, {3, 4, 0.5, 5, -2, INF, -2, 1}},
        new double[] {6, -12, 0.25, NZ, -INF, NAN, -3, NAN}, (sd, x) -> sd.math().mul(x[0], x[1]));
    elementwise(c, "div", "divide", FLOATS,
        new double[][] {{6, -12, 1, 1, -1, 0, INF, NAN}, {3, 4, 4, 0, 0, 0, 2, 1}},
        new double[] {2, -3, 0.25, INF, -INF, NAN, INF, NAN}, (sd, x) -> sd.math().div(x[0], x[1]));
    elementwise(c, "neg", "neg", FLOATS,
        new double[][] {{1, -2, 0, NZ, INF, -INF, NAN, 0.5}},
        new double[] {-1, 2, NZ, 0, -INF, INF, NAN, -0.5}, (sd, x) -> sd.math().neg(x[0]));
    elementwise(c, "abs", "abs", FLOATS,
        new double[][] {{1, -2, 0, NZ, INF, -INF, NAN, -0.5}},
        new double[] {1, 2, 0, 0, INF, INF, NAN, 0.5}, (sd, x) -> sd.math().abs(x[0]));

    // Integer arithmetic: non-negative tables run at every integer storage, signed ones at signed.
    elementwise(c, "add", "add", INTEGERS, new double[][] {{1, 2, 100, 0}, {2, 3, 20, 0}},
        new double[] {3, 5, 120, 0}, (sd, x) -> sd.math().add(x[0], x[1]));
    elementwise(c, "add", "add", SIGNED, new double[][] {{-3, -100, 50, -1}, {1, -20, -60, 1}},
        new double[] {-2, -120, -10, 0}, (sd, x) -> sd.math().add(x[0], x[1]));
    elementwise(c, "sub", "subtract", INTEGERS, new double[][] {{5, 9, 100, 7}, {3, 9, 20, 0}},
        new double[] {2, 0, 80, 7}, (sd, x) -> sd.math().sub(x[0], x[1]));
    elementwise(c, "mul", "multiply", INTEGERS, new double[][] {{2, 3, 10, 0}, {3, 4, 12, 9}},
        new double[] {6, 12, 120, 0}, (sd, x) -> sd.math().mul(x[0], x[1]));
    elementwise(c, "div", "divide", INTEGERS, new double[][] {{7, 9, 100, 8}, {2, 3, 7, 8}},
        new double[] {3, 3, 14, 1}, (sd, x) -> sd.math().div(x[0], x[1]));
    elementwise(c, "neg", "neg", SIGNED, new double[][] {{1, -2, 0, 5}},
        new double[] {-1, 2, 0, -5}, (sd, x) -> sd.math().neg(x[0]));
    elementwise(c, "abs", "abs", SIGNED, new double[][] {{1, -2, 0, -5}},
        new double[] {1, 2, 0, 5}, (sd, x) -> sd.math().abs(x[0]));

    // POW / FMOD.
    elementwise(c, "pow", "pow", FLOATS,
        new double[][] {{2, 3, 4, -2, 0, 1, 2, 9}, {3, 2, 0.5, 2, 0, 10, -1, 0.5}},
        new double[] {8, 9, 2, 4, 1, 1, 0.5, 3}, (sd, x) -> sd.math().pow(x[0], x[1]));
    elementwise(c, "fmod", "fmod", FLOATS,
        new double[][] {{7, -7, 7, -7, 5.5, 1, 0, INF}, {3, 3, -3, -3, 2, 0, 3, 2}},
        new double[] {1, -1, 1, -1, 1.5, NAN, 0, NAN}, (sd, x) -> new FModOp(sd, x[0], x[1]).outputVariable());
    elementwise(c, "fmod", "fmod", INTEGERS, new double[][] {{7, 9, 100, 8}, {3, 4, 7, 8}},
        new double[] {1, 1, 2, 0}, (sd, x) -> new FModOp(sd, x[0], x[1]).outputVariable());

    // MIN / MAX (shared compositions, exercised here at their primitive use).
    elementwise(c, "min", "minimum", FLOATS, new double[][] {{1, 5, -3, 2.5}, {2, 3, -4, 2.5}},
        new double[] {1, 3, -4, 2.5}, (sd, x) -> sd.math().min(x[0], x[1]));
    elementwise(c, "max", "maximum", FLOATS, new double[][] {{1, 5, -3, 2.5}, {2, 3, -4, 2.5}},
        new double[] {2, 5, -3, 2.5}, (sd, x) -> sd.math().max(x[0], x[1]));
    elementwise(c, "min", "minimum", INTEGERS, new double[][] {{1, 5, 100, 7}, {2, 3, 100, 0}},
        new double[] {1, 3, 100, 0}, (sd, x) -> sd.math().min(x[0], x[1]));
    elementwise(c, "max", "maximum", INTEGERS, new double[][] {{1, 5, 100, 7}, {2, 3, 100, 0}},
        new double[] {2, 5, 100, 7}, (sd, x) -> sd.math().max(x[0], x[1]));

    // Comparisons -> BOOL. Float table: NaN is unordered, -0 == +0.
    double[][] fcmp = {{1, 2, 3, NAN, NZ, INF, -INF, 5}, {2, 2, 2, 1, 0, INF, 1, NAN}};
    predicate(c, "cmp_lt", "less", FLOATS, fcmp, new double[] {1, 0, 0, 0, 0, 0, 1, 0}, (sd, x) -> x[0].lt(x[1]));
    predicate(c, "cmp_le", "less_equal", FLOATS, fcmp, new double[] {1, 1, 0, 0, 1, 1, 1, 0}, (sd, x) -> x[0].lte(x[1]));
    predicate(c, "cmp_gt", "greater", FLOATS, fcmp, new double[] {0, 0, 1, 0, 0, 0, 0, 0}, (sd, x) -> x[0].gt(x[1]));
    predicate(c, "cmp_ge", "greater_equal", FLOATS, fcmp, new double[] {0, 1, 1, 0, 1, 1, 0, 0}, (sd, x) -> x[0].gte(x[1]));
    predicate(c, "cmp_eq", "equals", FLOATS, fcmp, new double[] {0, 1, 0, 0, 1, 1, 0, 0}, (sd, x) -> x[0].eq(x[1]));
    predicate(c, "cmp_ne", "not_equals", FLOATS, fcmp, new double[] {1, 0, 1, 1, 0, 0, 1, 1}, (sd, x) -> x[0].neq(x[1]));
    double[][] icmp = {{1, 2, 3, 0}, {2, 2, 2, 0}};
    predicate(c, "cmp_lt", "less", INTEGERS, icmp, new double[] {1, 0, 0, 0}, (sd, x) -> x[0].lt(x[1]));
    predicate(c, "cmp_le", "less_equal", INTEGERS, icmp, new double[] {1, 1, 0, 1}, (sd, x) -> x[0].lte(x[1]));
    predicate(c, "cmp_gt", "greater", INTEGERS, icmp, new double[] {0, 0, 1, 0}, (sd, x) -> x[0].gt(x[1]));
    predicate(c, "cmp_ge", "greater_equal", INTEGERS, icmp, new double[] {0, 1, 1, 1}, (sd, x) -> x[0].gte(x[1]));
    predicate(c, "cmp_eq", "equals", INTEGERS, icmp, new double[] {0, 1, 0, 1}, (sd, x) -> x[0].eq(x[1]));
    predicate(c, "cmp_ne", "not_equals", INTEGERS, icmp, new double[] {1, 0, 1, 0}, (sd, x) -> x[0].neq(x[1]));

    // Logical (BOOL storage).
    DataType[] bool = {DataType.BOOL};
    double[][] tt = {{1, 1, 0, 0}, {1, 0, 1, 0}};
    elementwise(c, "and", "boolean_and", bool, tt, new double[] {1, 0, 0, 0}, (sd, x) -> sd.math().and(x[0], x[1]));
    elementwise(c, "or", "boolean_or", bool, tt, new double[] {1, 1, 1, 0}, (sd, x) -> sd.math().or(x[0], x[1]));
    elementwise(c, "not", "boolean_not", bool, new double[][] {{1, 0, 1, 0}}, new double[] {0, 1, 0, 1},
        (sd, x) -> byName(sd, "boolean_not", DataType.BOOL, x));

    // SELECT: where(x, y, condition) picks x where the condition holds.
    for (DataType t : concat(FLOATS, INTEGERS)) {
      c.add(new Case("EXPR", "select", "where", t, new DataType[] {DataType.BOOL, t, t}, shapes(3, 4),
          new double[][] {{1, 0, 1, 0}, {1, 2, 3, 4}, {10, 20, 30, 40}}, t, new double[] {1, 20, 3, 40},
          (sd, x) -> sd.where(x[1], x[2], x[0])));
    }

    // Bitwise / shifts (non-negative operands, every integer storage).
    elementwise(c, "bit_and", "bitwise_and", INTEGERS, new double[][] {{12, 10, 0, 7}, {10, 6, 5, 7}},
        new double[] {8, 2, 0, 7}, (sd, x) -> sd.bitwise().and(x[0], x[1]));
    elementwise(c, "bit_or", "bitwise_or", INTEGERS, new double[][] {{12, 10, 0, 7}, {10, 6, 5, 7}},
        new double[] {14, 14, 5, 7}, (sd, x) -> sd.bitwise().or(x[0], x[1]));
    elementwise(c, "bit_xor", "bitwise_xor", INTEGERS, new double[][] {{12, 10, 0, 7}, {10, 6, 5, 7}},
        new double[] {6, 12, 5, 0}, (sd, x) -> sd.bitwise().xor(x[0], x[1]));
    elementwise(c, "shl", "shift_bits", INTEGERS, new double[][] {{1, 3, 5, 0}, {1, 2, 3, 4}},
        new double[] {2, 12, 40, 0}, (sd, x) -> sd.bitwise().leftShift(x[0], x[1]));
    elementwise(c, "shr", "rshift_bits", INTEGERS, new double[][] {{8, 12, 40, 7}, {1, 2, 3, 1}},
        new double[] {4, 3, 5, 3}, (sd, x) -> sd.bitwise().rightShift(x[0], x[1]));
    for (DataType t : INTEGERS) {
      // ~x: -x-1 in a signed storage, (2^bits - 1) - x in an unsigned one. UINT64's complement of a
      // small value is not a double-exact number, so it is asserted through its low bits below.
      if (t == DataType.UINT64) continue;
      double[] x = {0, 1, 5, 100};
      double[] e = new double[x.length];
      for (int i = 0; i < x.length; i++) e[i] = isUnsigned(t) ? Math.pow(2, t.width() * 8) - 1 - x[i] : -x[i] - 1;
      c.add(new Case("EXPR", "bit_not", "toggle_bits", t, new DataType[] {t}, shapes(1, 4), new double[][] {x}, t, e,
          (sd, v) -> byName(sd, "toggle_bits", t, v)));
    }

    // Transcendentals / rounding: inputs whose results are exact in every float storage.
    elementwise(c, "sqrt", "sqrt", FLOATS, new double[][] {{4, 9, 0.25, 0, NZ, INF, -1, NAN}},
        new double[] {2, 3, 0.5, 0, NZ, INF, NAN, NAN}, (sd, x) -> sd.math().sqrt(x[0]));
    elementwise(c, "log", "log", FLOATS, new double[][] {{1, INF, -1, NAN}},
        new double[] {0, INF, NAN, NAN}, (sd, x) -> sd.math().log(x[0]));
    elementwise(c, "sin", "sin", FLOATS, new double[][] {{0, NZ, INF, -INF, NAN}},
        new double[] {0, NZ, NAN, NAN, NAN}, (sd, x) -> sd.math().sin(x[0]));
    elementwise(c, "floor", "floor", FLOATS, new double[][] {{1.5, -1.5, 2, NZ, 0.5, -0.5, INF, NAN}},
        new double[] {1, -2, 2, NZ, 0, -1, INF, NAN}, (sd, x) -> sd.math().floor(x[0]));
    elementwise(c, "ceil", "ceil", FLOATS, new double[][] {{1.5, -1.5, 2, -0.5, INF, NAN}},
        new double[] {2, -1, 2, NZ, INF, NAN}, (sd, x) -> sd.math().ceil(x[0]));
    // Native sd_exp clamps its input to [-88, 88] (templatemath.h), so -inf
    // gives exp(-88), not 0.
    elementwise(c, "exp", "exp", FLOATS, new double[][] {{0, NZ, NAN, -INF}},
        new double[] {1, 1, NAN, Math.exp(-88)}, (sd, x) -> sd.math().exp(x[0]));
    elementwise(c, "cos", "cos", FLOATS, new double[][] {{0, NZ, INF, NAN}},
        new double[] {1, 1, NAN, NAN}, (sd, x) -> sd.math().cos(x[0]));
    elementwise(c, "tanh", "tanh", FLOATS, new double[][] {{0, NZ, INF, -INF, NAN}},
        new double[] {0, NZ, 1, -1, NAN}, (sd, x) -> sd.math().tanh(x[0]));

    // CONVERT: each (from, to) pair through the central conversion rule.
    convert(c, DataType.FLOAT, DataType.INT, new double[] {1.5, -1.5, 2.9, -2.9}, new double[] {1, -1, 2, -2});
    convert(c, DataType.DOUBLE, DataType.FLOAT, new double[] {0.5, -2, 1e300, NZ}, new double[] {0.5, -2, INF, NZ});
    convert(c, DataType.FLOAT, DataType.HALF, new double[] {1, 0.5, 65504, 1e6}, new double[] {1, 0.5, 65504, INF});
    convert(c, DataType.FLOAT, DataType.BFLOAT16, new double[] {1, -0.5, NZ, INF}, new double[] {1, -0.5, NZ, INF});
    convert(c, DataType.INT, DataType.FLOAT, new double[] {1, -2, 16777216, 7}, new double[] {1, -2, 16777216, 7});
    convert(c, DataType.FLOAT, DataType.BOOL, new double[] {0, NZ, 2, -3}, new double[] {0, 0, 1, 1});
    convert(c, DataType.BOOL, DataType.FLOAT, new double[] {0, 1, 1, 0}, new double[] {0, 1, 1, 0});
    convert(c, DataType.INT, DataType.BYTE, new double[] {1, 127, -128, 300}, new double[] {1, 127, -128, 44});
    convert(c, DataType.HALF, DataType.DOUBLE, new double[] {1, -0.5, 65504, NZ}, new double[] {1, -0.5, 65504, NZ});

    // BITCAST: raw IEEE-754 bits reinterpreted as INT32.
    c.add(new Case("EXPR", "bitcast", "bitcast", DataType.FLOAT, new DataType[] {DataType.FLOAT}, shapes(1, 4),
        new double[][] {{1, NZ, 2, -1}}, DataType.INT, new double[] {1065353216, -2147483648.0, 1073741824, -1082130432},
        (sd, x) -> {
          DynamicCustomOp op = byNameOp(sd, "bitcast", DataType.INT, x);
          op.addIArgument(DataType.INT.toInt());
          return op.outputVariables()[0];
        }));

    // TensorOps.
    for (DataType t : FLOATS) {
      // A streaming lane folds the sum over its inputs' CHUNKs (MapTemplates.h admitKernelExprMapFold).
      for (String token : new String[] {"REDUCE", "CHUNK"}) {
        c.add(new Case("TENSOR", token, "reduce_sum", t, new DataType[] {t}, new long[][] {{2, 3}},
            new double[][] {{1, 2, 3, 4, 5, 6}}, t, new double[] {5, 7, 9}, (sd, x) -> x[0].sum(0)));
      }
      // A scan's collective phases are LOOP + WHEN (ScanStageHooks.h requireTokens); PREFIX is the
      // strict-prefix read below, not a prefix sum.
      for (String token : new String[] {"WHEN", "LOOP"}) {
        c.add(new Case("TENSOR", token, "cumsum", t, new DataType[] {t}, new long[][] {{4}},
            new double[][] {{1, 2, 3, 4}}, t, new double[] {1, 3, 6, 10}, (sd, x) -> sd.cumsum(x[0], false, false, 0)));
      }
      c.add(new Case("TENSOR", "CONTRACT", "matmul", t, new DataType[] {t, t}, new long[][] {{2, 2}, {2, 2}},
          new double[][] {{1, 2, 3, 4}, {5, 6, 7, 8}}, t, new double[] {19, 22, 43, 50}, (sd, x) -> x[0].mmul(x[1])));
      c.add(new Case("TENSOR", "PERMUTE", "permute", t, new DataType[] {t}, new long[][] {{2, 3}},
          new double[][] {{1, 2, 3, 4, 5, 6}}, t, new double[] {1, 4, 2, 5, 3, 6}, (sd, x) -> x[0].permute(1, 0)));
      c.add(new Case("TENSOR", "BROADCAST", "add", t, new DataType[] {t, t}, new long[][] {{2, 3}, {3}},
          new double[][] {{1, 2, 3, 4, 5, 6}, {10, 20, 30}}, t, new double[] {11, 22, 33, 14, 25, 36},
          (sd, x) -> sd.math().add(x[0], x[1])));
      // An index read's address program is OFFSET, its read TAKE.
      for (String token : new String[] {"TAKE", "OFFSET"}) {
        c.add(new Case("TENSOR", token, "gather", t, new DataType[] {t, DataType.INT}, new long[][] {{4}, {3}},
            new double[][] {{10, 20, 30, 40}, {3, 0, 2}}, t, new double[] {40, 10, 30},
            (sd, x) -> sd.gather(x[0], x[1], 0)));
      }
      c.add(new Case("TENSOR", "RESHAPE", "reshape", t, new DataType[] {t}, new long[][] {{2, 3}},
          new double[][] {{1, 2, 3, 4, 5, 6}}, t, new double[] {1, 2, 3, 4, 5, 6}, (sd, x) -> x[0].reshape(3, 2)));
      c.add(new Case("EXPR", "reduce_position", "argmax", t, new DataType[] {t}, new long[][] {{5}},
          new double[][] {{1, 5, 3, 5, 2}}, DataType.LONG, new double[] {1}, (sd, x) -> sd.argmax(x[0], 0)));
    }
    remainingExprPrimitives(c);
    remainingTensorPrimitives(c);
    sizeSweepRows(c);
    integralPromotionRows(c);
    unsignedStablehloRows(c);
    doubleAccumulationRows(c);
    edgeValueRows(c);
    convertMatrixRows(c);
    layoutRows(c);
    shapeRows(c);
    mixedTypeRows(c);
    fusedChainRows(c);
    return c;
  }

  /**
   * Chains of two members in one segment, so a lane's range emission (producer plus MAP epilogue,
   * or a MAP chain at one position) is held to native: MAP->MAP, MAP->REDUCE, REDUCE->MAP,
   * NORM->MAP, CONTRACT->MAP, and an integer MAP chain. The row's op is the chain's last member.
   */
  private static void fusedChainRows(List<Case> c) {
    for (DataType t : FLOATS) {
      c.add(new Case("FUSED", "MAP.MAP", "exp", t, new DataType[] {t, t}, new long[][] {{3, 5}, {3, 5}},
          new double[][] {ramp(15, 0), ramp(15, 1)}, t, null, (sd, x) -> sd.math().exp(sd.math().add(x[0], x[1])))
          .after("add"));
      c.add(new Case("FUSED", "MAP.REDUCE", "reduce_sum", t, new DataType[] {t, t}, new long[][] {{3, 5}, {3, 5}},
          new double[][] {ramp(15, 2), ramp(15, 3)}, t, null, (sd, x) -> sd.math().mul(x[0], x[1]).sum(1))
          .after("multiply"));
      c.add(new Case("FUSED", "REDUCE.MAP", "add", t, new DataType[] {t, t}, new long[][] {{3, 5}, {3}},
          new double[][] {ramp(15, 4), ramp(3, 5)}, t, null, (sd, x) -> sd.math().add(x[0].sum(1), x[1]))
          .after("reduce_sum"));
      c.add(new Case("FUSED", "NORM.MAP", "multiply", t, new DataType[] {t, t}, new long[][] {{3, 5}, {3, 5}},
          new double[][] {ramp(15, 6), ramp(15, 7)}, t, null,
          (sd, x) -> sd.math().mul(sd.nn().softmax(x[0], -1), x[1])).after("softmax"));
      c.add(new Case("FUSED", "CONTRACT.MAP", "add", t, new DataType[] {t, t, t},
          new long[][] {{3, 5}, {5, 4}, {4}}, new double[][] {ramp(15, 8), ramp(20, 9), ramp(4, 10)}, t, null,
          (sd, x) -> sd.math().add(x[0].mmul(x[1]), x[2])).after("matmul"));
    }
    for (DataType t : new DataType[] {DataType.INT, DataType.LONG}) {
      c.add(new Case("FUSED", "MAP.MAP.int", "bitwise_and", t, new DataType[] {t, t, t}, shapes(3, 6),
          new double[][] {{1, 2, 3, 100, 0, 7}, {4, 1, 3, 27, 9, 1}, {15, 15, 7, 255, 3, 1}}, t, null,
          (sd, x) -> sd.bitwise().and(sd.math().add(x[0], x[1]), x[2])).after("add"));
    }
  }

  // ── Coverage beyond one row per primitive ─────────────────────────────────

  /**
   * Lengths that cross every association boundary a lane folds or tiles at: reduce-block tiers
   * (32/64/128/256), a Triton tile (1024), native CPU's threaded chunking of a whole-array fold, and
   * odd lengths no power-of-two split divides. Native-defined: a lane must reproduce native's own
   * association bit for bit, not merely a correctly rounded sum.
   */
  private static final int[] SWEEP = {1, 33, 129, 1025, 4099, 65537};

  private static double[] ramp(int n, int salt) {
    double[] v = new double[n];
    for (int i = 0; i < n; i++) v[i] = Math.sin(0.37 * (i + salt)) * (1 + (i % 7)) / 3.0;
    return v;
  }

  private static void sizeSweepRows(List<Case> c) {
    for (DataType t : FLOATS) {
      for (int n : SWEEP) {
        String size = ".n" + n;
        c.add(new Case("SIZE", "REDUCE.whole" + size, "reduce_sum", t, new DataType[] {t}, new long[][] {{n}},
            new double[][] {ramp(n, 0)}, t, null, (sd, x) -> x[0].sum()));
        c.add(new Case("SIZE", "REDUCE.rows" + size, "reduce_sum", t, new DataType[] {t}, new long[][] {{3, n}},
            new double[][] {ramp(3 * n, 1)}, t, null, (sd, x) -> x[0].sum(1)));
        c.add(new Case("SIZE", "LOOP" + size, "cumsum", t, new DataType[] {t}, new long[][] {{n}},
            new double[][] {ramp(n, 2)}, t, null, (sd, x) -> sd.cumsum(x[0], false, false, 0)));
        c.add(new Case("SIZE", "NORM" + size, "softmax", t, new DataType[] {t}, new long[][] {{2, n}},
            new double[][] {ramp(2 * n, 3)}, t, null, (sd, x) -> sd.nn().softmax(x[0], -1)));
        c.add(new Case("SIZE", "MAP" + size, "add", t, new DataType[] {t, t}, new long[][] {{n}, {n}},
            new double[][] {ramp(n, 4), ramp(n, 5)}, t, null, (sd, x) -> sd.math().add(x[0], x[1])));
        c.add(new Case("SIZE", "CONTRACT.k" + n, "matmul", t, new DataType[] {t, t}, new long[][] {{2, n}, {n, 3}},
            new double[][] {ramp(2 * n, 6), ramp(3 * n, 7)}, t, null, (sd, x) -> x[0].mmul(x[1])));
      }
    }
  }

  /**
   * Float-valued math over integer storage: the rows rewritten through the integral promotion
   * (composeIntegralPromotionGraph and its CONVERT pairs) at every integer width, narrow and wide.
   * Output dtype and values are native's.
   */
  private static void integralPromotionRows(List<Case> c) {
    double[][] one = {{0, 1, 2, 3, 7, 100}};
    double[][] powArgs = {{2, 3, 1, 0, 5, 2}, {3, 2, 7, 3, 1, 6}};
    double[][] atanArgs = {{0, 1, 2, 3, 7, 100}, {1, 1, 3, 2, 7, 1}};
    for (DataType t : INTEGERS) {
      promoted(c, "pow", t, powArgs, (sd, x) -> sd.math().pow(x[0], x[1]));
      promoted(c, "atan2", t, atanArgs, (sd, x) -> sd.math().atan2(x[0], x[1]));
      promoted(c, "square", t, one, (sd, x) -> sd.math().square(x[0]));
      promoted(c, "tanh", t, one, (sd, x) -> sd.math().tanh(x[0]));
      promoted(c, "sqrt", t, one, (sd, x) -> sd.math().sqrt(x[0]));
      promoted(c, "log1p", t, one, (sd, x) -> sd.math().log1p(x[0]));
    }
  }

  private static void promoted(List<Case> c, String op, DataType t, double[][] inputs,
                               BiFunction<SameDiff, SDVariable[], SDVariable> build) {
    DataType[] in = new DataType[inputs.length];
    Arrays.fill(in, t);
    c.add(new Case("PROMOTE", op, op, t, in, shapes(inputs.length, inputs[0].length), inputs, null, null, build));
  }

  /**
   * IEEE edge values through float math (subnormals of each width, signed zero, infinities, NaN,
   * exp's clamp edges, overflow to infinity) and wraparound of integer arithmetic where C++ defines
   * it (narrow signed types promote to int before narrowing back; unsigned arithmetic is modular).
   * INT32/INT64 signed overflow, INT_MIN / -1 and shifts by at least the width are undefined in the
   * native kernels and have no row.
   */
  private static void edgeValueRows(List<Case> c) {
    double[] edges = {Float.MIN_VALUE, -Float.MIN_VALUE, 1e-40, -1e-40, Double.MIN_VALUE, NZ, 0, INF, -INF, NAN,
        88.7, -103.9, 1e38, -1e38, 65520, 0.5};
    double[] rotated = new double[edges.length];
    for (int i = 0; i < edges.length; i++) rotated[i] = edges[(i + 5) % edges.length];
    double[][] unary = {edges};
    double[][] binary = {edges, rotated};
    nativeEdge(c, "sqrt", unary, (sd, x) -> sd.math().sqrt(x[0]));
    nativeEdge(c, "exp", unary, (sd, x) -> sd.math().exp(x[0]));
    nativeEdge(c, "log", unary, (sd, x) -> sd.math().log(x[0]));
    nativeEdge(c, "tanh", unary, (sd, x) -> sd.math().tanh(x[0]));
    nativeEdge(c, "floor", unary, (sd, x) -> sd.math().floor(x[0]));
    nativeEdge(c, "ceil", unary, (sd, x) -> sd.math().ceil(x[0]));
    nativeEdge(c, "round", unary, (sd, x) -> sd.math().round(x[0]));
    nativeEdge(c, "sin", unary, (sd, x) -> sd.math().sin(x[0]));
    nativeEdge(c, "cos", unary, (sd, x) -> sd.math().cos(x[0]));
    nativeEdge(c, "atan", unary, (sd, x) -> sd.math().atan(x[0]));
    nativeEdge(c, "expm1", unary, (sd, x) -> sd.math().expm1(x[0]));
    nativeEdge(c, "log1p", unary, (sd, x) -> sd.math().log1p(x[0]));
    nativeEdge(c, "erf", unary, (sd, x) -> sd.math().erf(x[0]));
    nativeEdge(c, "sigmoid", unary, (sd, x) -> sd.nn().sigmoid(x[0]));
    nativeEdge(c, "abs", unary, (sd, x) -> sd.math().abs(x[0]));
    nativeEdge(c, "add", binary, (sd, x) -> sd.math().add(x[0], x[1]));
    nativeEdge(c, "multiply", binary, (sd, x) -> sd.math().mul(x[0], x[1]));
    nativeEdge(c, "divide", binary, (sd, x) -> sd.math().div(x[0], x[1]));
    nativeEdge(c, "pow", binary, (sd, x) -> sd.math().pow(x[0], x[1]));
    nativeEdge(c, "atan2", binary, (sd, x) -> sd.math().atan2(x[0], x[1]));
    nativeEdge(c, "minimum", binary, (sd, x) -> sd.math().min(x[0], x[1]));
    nativeEdge(c, "maximum", binary, (sd, x) -> sd.math().max(x[0], x[1]));

    DataType[] wrapping = {DataType.BYTE, DataType.SHORT, DataType.UBYTE, DataType.UINT16, DataType.UINT32,
        DataType.UINT64};
    for (DataType t : wrapping) {
      double max = maxOf(t);
      double min = minOf(t);
      double[][] addArgs = {{max, max, 1, min, 0}, {1, max, max, min, 0}};
      double[][] subArgs = {{min, 0, max, min, 1}, {1, 1, min, max, 1}};
      double[][] mulArgs = {{max, 2, 16, min, 3}, {2, max, 16, 2, 3}};
      c.add(edgeRow("add", t, addArgs, (sd, x) -> sd.math().add(x[0], x[1])));
      c.add(edgeRow("subtract", t, subArgs, (sd, x) -> sd.math().sub(x[0], x[1])));
      c.add(edgeRow("multiply", t, mulArgs, (sd, x) -> sd.math().mul(x[0], x[1])));
    }
    wideIntegerRows(c);
    rangeValueRows(c);
  }

  /**
   * Transcendentals over the arguments a sampler feeds them, where no result is exact in any
   * storage: an angle across the whole of [0, 2 pi) (Box-Muller's trig argument, including angles
   * beside pi/2 and 3 pi/2, where the result is near zero and an argument-reduction error shows as
   * many units in the last place), a uniform draw across (0, 1) through log, and the radicand
   * -2 log(u). Native is the reference; each lane is held to it by its declared numerics.
   */
  private static void rangeValueRows(List<Case> c) {
    final int n = 64;
    double[] angles = new double[n];
    double[] uniforms = new double[n];
    double[] radicands = new double[n];
    for (int i = 0; i < n; i++) {
      angles[i] = (i + 0.37) * (2 * Math.PI / n);
      uniforms[i] = (i + 0.61) / n;
      radicands[i] = -2 * Math.log(uniforms[i]);
    }
    rangeRow(c, "cos", angles, (sd, x) -> sd.math().cos(x[0]));
    rangeRow(c, "sin", angles, (sd, x) -> sd.math().sin(x[0]));
    rangeRow(c, "tan", angles, (sd, x) -> sd.math().tan(x[0]));
    rangeRow(c, "log", uniforms, (sd, x) -> sd.math().log(x[0]));
    rangeRow(c, "sqrt", radicands, (sd, x) -> sd.math().sqrt(x[0]));
    rangeRow(c, "exp", angles, (sd, x) -> sd.math().exp(x[0]));
    // Two constant operations in one segment (Box-Muller's angle is the eps-clamped draw times 2 pi).
    // Natively each rounds on its own, so a lane that folds the constants together -- (x + a) * b as
    // x * b + a * b, (x * a) * b as x * (a * b), (x + a) + b as x + (a + b) -- differs in the last place.
    for (DataType t : FLOATS) {
      DataType[] in = {t};
      double[][] draws = {uniforms};
      c.add(new Case("RANGE", "ADD.MUL.const", "mul_scalar", t, in, shapes(1, n), draws, t, null,
          (sd, x) -> x[0].add(0.3).mul(2 * Math.PI)).after("add_scalar"));
      c.add(new Case("RANGE", "MUL.MUL.const", "mul_scalar", t, in, shapes(1, n), draws, t, null,
          (sd, x) -> x[0].mul(0.7).mul(2 * Math.PI)).after("mul_scalar"));
      c.add(new Case("RANGE", "ADD.ADD.const", "add_scalar", t, in, shapes(1, n), draws, t, null,
          (sd, x) -> x[0].add(0.3).add(1.7)).after("add_scalar"));
    }
  }

  private static void rangeRow(List<Case> c, String op, double[] inputs,
                               BiFunction<SameDiff, SDVariable[], SDVariable> build) {
    for (DataType t : FLOATS)
      c.add(new Case("RANGE", primitiveOf(op), op, t, new DataType[] {t}, shapes(1, inputs.length),
          new double[][] {inputs}, t, null, build));
  }

  /**
   * 64-bit values no double holds: UINT64 past 2^63 (unsigned compare, divide and modular
   * arithmetic must not go through a signed or floating carrier) and INT64 past 2^53, through
   * arithmetic, bitwise ops, min/max and conversion to floating types. Signed operands are chosen so
   * no INT64 operation overflows (undefined natively).
   */
  private static void wideIntegerRows(List<Case> c) {
    long[] u0 = {(1L << 53) + 1, -1L, Long.MIN_VALUE + 1, 12345678901234567L, 1};
    long[] u1 = {1, 1, Long.MAX_VALUE, 3, -1L};
    // add and subtract both stay in range: MAX-1 + 1 = MAX, MIN+1 - 1 = MIN.
    long[] s0 = {(1L << 53) + 1, Long.MAX_VALUE - 1, Long.MIN_VALUE + 1, -12345678901234567L, 1};
    long[] s1 = {3, 1, 1, 7, -1};
    Map<String, BiFunction<SameDiff, SDVariable[], SDVariable>> binary = new LinkedHashMap<>();
    binary.put("add", (sd, x) -> sd.math().add(x[0], x[1]));
    binary.put("subtract", (sd, x) -> sd.math().sub(x[0], x[1]));
    binary.put("divide", (sd, x) -> sd.math().div(x[0], x[1]));
    binary.put("minimum", (sd, x) -> sd.math().min(x[0], x[1]));
    binary.put("maximum", (sd, x) -> sd.math().max(x[0], x[1]));
    binary.put("bitwise_and", (sd, x) -> sd.bitwise().and(x[0], x[1]));
    binary.put("bitwise_or", (sd, x) -> sd.bitwise().or(x[0], x[1]));
    binary.put("bitwise_xor", (sd, x) -> sd.bitwise().xor(x[0], x[1]));
    for (Map.Entry<String, BiFunction<SameDiff, SDVariable[], SDVariable>> e : binary.entrySet()) {
      c.add(wideRow(e.getKey(), DataType.UINT64, new long[][] {u0, u1}, DataType.UINT64, e.getValue()));
      c.add(wideRow(e.getKey(), DataType.LONG, new long[][] {s0, s1}, DataType.LONG, e.getValue()));
    }
    // Unsigned modular multiply; the signed table would overflow.
    c.add(wideRow("multiply", DataType.UINT64, new long[][] {u0, u1}, DataType.UINT64,
        (sd, x) -> sd.math().mul(x[0], x[1])));
    for (DataType to : new DataType[] {DataType.DOUBLE, DataType.FLOAT, DataType.HALF}) {
      c.add(wideRow("cast", DataType.UINT64, new long[][] {u0}, to, (sd, x) -> x[0].castTo(to)));
      c.add(wideRow("cast", DataType.LONG, new long[][] {s0}, to, (sd, x) -> x[0].castTo(to)));
    }
    c.add(wideRow("cast", DataType.UINT64, new long[][] {u0}, DataType.LONG, (sd, x) -> x[0].castTo(DataType.LONG)));
    c.add(wideRow("cast", DataType.LONG, new long[][] {s0}, DataType.UINT64, (sd, x) -> x[0].castTo(DataType.UINT64)));
  }

  private static Case wideRow(String op, DataType t, long[][] exact, DataType outputType,
                              BiFunction<SameDiff, SDVariable[], SDVariable> build) {
    DataType[] in = new DataType[exact.length];
    Arrays.fill(in, t);
    double[][] shown = new double[exact.length][];
    for (int k = 0; k < exact.length; k++) {
      shown[k] = new double[exact[k].length];
      for (int i = 0; i < exact[k].length; i++)
        shown[k][i] = t == DataType.UINT64 ? Double.parseDouble(Long.toUnsignedString(exact[k][i])) : exact[k][i];
    }
    return new Case("WIDE", primitiveOf(op), op, t, in, shapes(exact.length, exact[0].length), shown, outputType,
        null, build, Layout.C, exact);
  }

  /**
   * The KernelSpec ExprOp a single-op EDGE/WIDE case exercises, spelled as the enumerator (lowercase), so
   * the case is attributed to that primitive. An op with no single primitive (sigmoid, a composition)
   * keeps its op name.
   */
  private static final Map<String, String> OP_PRIMITIVES = Map.of(
      "multiply", "mul", "divide", "div", "subtract", "sub", "minimum", "min", "maximum", "max",
      "cast", "convert");

  private static String primitiveOf(String op) {
    return OP_PRIMITIVES.getOrDefault(op, op);
  }

  private static void nativeEdge(List<Case> c, String op, double[][] inputs,
                                 BiFunction<SameDiff, SDVariable[], SDVariable> build) {
    for (DataType t : FLOATS) c.add(edgeRow(op, t, inputs, build));
  }

  private static Case edgeRow(String op, DataType t, double[][] inputs,
                              BiFunction<SameDiff, SDVariable[], SDVariable> build) {
    DataType[] in = new DataType[inputs.length];
    Arrays.fill(in, t);
    return new Case("EDGE", primitiveOf(op), op, t, in, shapes(inputs.length, inputs[0].length), inputs, t, null,
        build);
  }

  /** The largest value of integer type `t` a double input holds exactly (2^63 for UINT64). */
  private static double maxOf(DataType t) {
    switch (t) {
      case BYTE: return Byte.MAX_VALUE;
      case SHORT: return Short.MAX_VALUE;
      case UBYTE: return 255;
      case UINT16: return 65535;
      case UINT32: return 4294967295.0;
      case UINT64: return 9.223372036854775808E18;
      default: throw new IllegalArgumentException("no wrapping range for " + t);
    }
  }

  private static double minOf(DataType t) {
    switch (t) {
      case BYTE: return Byte.MIN_VALUE;
      case SHORT: return Short.MIN_VALUE;
      default: return 0;
    }
  }

  /**
   * Every ordered pair of the 13 storage types, each through values the conversion defines
   * natively: integer narrowing is modular, float narrowing rounds or overflows to infinity,
   * anything converts to BOOL by truthiness, and a float converts to an integer only from inside
   * the target's range (out-of-range and NaN float-to-integer conversion is undefined natively).
   */
  private static void convertMatrixRows(List<Case> c) {
    DataType[] all = concat(concat(FLOATS, INTEGERS), new DataType[] {DataType.BOOL});
    for (DataType from : all) {
      for (DataType to : all) {
        if (from == to) continue;
        List<Double> values = new ArrayList<>();
        if (from == DataType.BOOL) {
          Collections.addAll(values, 0.0, 1.0, 1.0, 0.0);
        } else {
          Collections.addAll(values, 0.0, 1.0, 2.0, 3.0, 7.0, 100.0, 127.0);
          boolean fromFloat = from.isFPType();
          boolean fromSigned = !fromFloat && !isUnsigned(from);
          if (fromFloat) Collections.addAll(values, 0.5, 1.5, 2.5, 126.75, -0.75);
          if (fromFloat && (to.isFPType() || to == DataType.BOOL))
            Collections.addAll(values, NZ, NAN, INF, -INF, -3.5, 1e5, 1e-8);
          if (fromSigned && to != DataType.BOOL) Collections.addAll(values, -1.0, -128.0);
          // Integer narrowing is modular; the source itself must hold the value.
          if (!fromFloat && from != DataType.BYTE && from != DataType.UBYTE && to != DataType.BOOL)
            Collections.addAll(values, 255.0, 256.0);
        }
        double[] in = values.stream().mapToDouble(Double::doubleValue).toArray();
        c.add(new Case("CONVERT", "convert", "cast", from, new DataType[] {from}, shapes(1, in.length),
            new double[][] {in}, to, null, (sd, x) -> x[0].castTo(to)));
      }
    }
  }

  /**
   * F-order, stepped-view and offset-view operands, held to the dense C-order answer, for the
   * primitive families whose addressing differs per layout: a MAP, a partial-axis REDUCE, a
   * CONTRACT, a PERMUTE, a scan, a NORM and an index read.
   */
  private static void layoutRows(List<Case> c) {
    DataType[] types = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF};
    for (Layout layout : Layout.values()) {
      for (DataType t : types) {
        c.add(new Case("LAYOUT", "MAP", "add", t, new DataType[] {t, t}, new long[][] {{3, 5}, {3, 5}},
            new double[][] {ramp(15, 0), ramp(15, 1)}, t, null, (sd, x) -> sd.math().add(x[0], x[1]), layout));
        c.add(new Case("LAYOUT", "MAP", "sin", t, new DataType[] {t}, new long[][] {{3, 5}},
            new double[][] {ramp(15, 2)}, t, null, (sd, x) -> sd.math().sin(x[0]), layout));
        c.add(new Case("LAYOUT", "REDUCE", "reduce_sum", t, new DataType[] {t}, new long[][] {{3, 5}},
            new double[][] {ramp(15, 3)}, t, null, (sd, x) -> x[0].sum(1), layout));
        c.add(new Case("LAYOUT", "CONTRACT", "matmul", t, new DataType[] {t, t}, new long[][] {{3, 5}, {5, 4}},
            new double[][] {ramp(15, 4), ramp(20, 5)}, t, null, (sd, x) -> x[0].mmul(x[1]), layout));
        c.add(new Case("LAYOUT", "PERMUTE", "permute", t, new DataType[] {t}, new long[][] {{3, 5}},
            new double[][] {ramp(15, 6)}, t, null, (sd, x) -> x[0].permute(1, 0), layout));
        c.add(new Case("LAYOUT", "LOOP", "cumsum", t, new DataType[] {t}, new long[][] {{3, 5}},
            new double[][] {ramp(15, 7)}, t, null, (sd, x) -> sd.cumsum(x[0], false, false, 1), layout));
        c.add(new Case("LAYOUT", "NORM", "softmax", t, new DataType[] {t}, new long[][] {{3, 5}},
            new double[][] {ramp(15, 8)}, t, null, (sd, x) -> sd.nn().softmax(x[0], -1), layout));
        c.add(new Case("LAYOUT", "TAKE", "gather", t, new DataType[] {t, DataType.INT}, new long[][] {{4, 5}, {3}},
            new double[][] {ramp(20, 9), {3, 0, 2}}, t, null, (sd, x) -> sd.gather(x[0], x[1], 0), layout));
      }
    }
  }

  /** Rank 0, rank 5, empty operands, and broadcasting across different ranks. */
  private static void shapeRows(List<Case> c) {
    for (DataType t : FLOATS) {
      c.add(new Case("SHAPE", "rank0", "add", t, new DataType[] {t, t}, new long[][] {{}, {}},
          new double[][] {{2.5}, {4}}, t, new double[] {6.5}, (sd, x) -> sd.math().add(x[0], x[1])));
      c.add(new Case("SHAPE", "rank5", "add", t, new DataType[] {t, t},
          new long[][] {{1, 2, 1, 3, 2}, {1, 2, 1, 3, 2}}, new double[][] {ramp(12, 0), ramp(12, 1)}, t, null,
          (sd, x) -> sd.math().add(x[0], x[1])));
      c.add(new Case("SHAPE", "empty", "add", t, new DataType[] {t, t}, new long[][] {{0}, {0}},
          new double[][] {{}, {}}, t, new double[0], (sd, x) -> sd.math().add(x[0], x[1])));
      c.add(new Case("SHAPE", "empty", "reduce_sum", t, new DataType[] {t}, new long[][] {{0}},
          new double[][] {{}}, t, null, (sd, x) -> x[0].sum()));
      c.add(new Case("SHAPE", "empty", "matmul", t, new DataType[] {t, t}, new long[][] {{2, 0}, {0, 3}},
          new double[][] {{}, {}}, t, null, (sd, x) -> x[0].mmul(x[1])));
      c.add(new Case("SHAPE", "broadcast_ranks", "add", t, new DataType[] {t, t}, new long[][] {{2, 1, 3}, {4, 1}},
          new double[][] {ramp(6, 2), ramp(4, 3)}, t, null, (sd, x) -> sd.math().add(x[0], x[1])));
    }
  }

  /** Operands of different storage types; the output dtype is native's promotion. */
  private static void mixedTypeRows(List<Case> c) {
    DataType[][] pairs = {
        {DataType.FLOAT, DataType.HALF}, {DataType.DOUBLE, DataType.FLOAT}, {DataType.BFLOAT16, DataType.FLOAT},
        {DataType.INT, DataType.FLOAT}, {DataType.LONG, DataType.INT}, {DataType.UBYTE, DataType.INT}};
    for (DataType[] pair : pairs) {
      double[][] args = {{1, 2.5, 3, 100, 0, 7}, {4, 0.5, 3, 27, 9, 1}};
      if (!pair[0].isFPType() || !pair[1].isFPType()) args = new double[][] {{1, 2, 3, 100, 0, 7}, {4, 1, 3, 27, 9, 1}};
      DataType[] in = {pair[0], pair[1]};
      String with = ".with" + LaneUnderTest.coverageDtypeCode(pair[1]);
      c.add(new Case("MIXED", "add" + with, "add", pair[0], in, shapes(2, 6), args, null, null,
          (sd, x) -> sd.math().add(x[0], x[1])));
      c.add(new Case("MIXED", "multiply" + with, "multiply", pair[0], in, shapes(2, 6), args, null, null,
          (sd, x) -> sd.math().mul(x[0], x[1])));
    }
  }

  /** The ExprOps beyond the arithmetic core, each through the smallest registered op that reaches it. */
  private static void remainingExprPrimitives(List<Case> c) {
    // Leaves: CONST_F (ones_as), SCALAR_PARAM (mul_scalar), INPUT (assign).
    for (DataType t : concat(FLOATS, INTEGERS)) {
      c.add(new Case("EXPR", "const", "ones_as", t, new DataType[] {t}, shapes(1, 4), new double[][] {{5, 0, 7, 2}}, t,
          new double[] {1, 1, 1, 1}, (sd, x) -> new OnesAs(sd, x[0]).outputVariable()));
      c.add(new Case("EXPR", "input", "assign", t, new DataType[] {t, t}, shapes(2, 4),
          new double[][] {{0, 0, 0, 0}, {5, 1, 7, 2}}, t, new double[] {5, 1, 7, 2},
          (sd, x) -> byName(sd, "assign", t, x)));
    }
    elementwise(c, "scalar", "mul_scalar", FLOATS, new double[][] {{1, -2, 0, NZ}}, new double[] {2.5, -5, 0, NZ},
        (sd, x) -> x[0].mul(2.5));

    // Float math with closed-form special values.
    elementwise(c, "erf", "erf", FLOATS, new double[][] {{0, NZ, INF, -INF, NAN}},
        new double[] {0, NZ, 1, -1, NAN}, (sd, x) -> sd.math().erf(x[0]));
    elementwise(c, "erfc", "erfc", FLOATS, new double[][] {{0, INF, -INF, NAN}},
        new double[] {1, 0, 2, NAN}, (sd, x) -> sd.math().erfc(x[0]));
    // Native ROUND is roundf (ties away from zero), RINT is rintf (ties to even).
    double[][] ties = {{0.5, -0.5, 1.5, 2.5, -2.5, NZ, INF, NAN}};
    elementwise(c, "round", "round", FLOATS, ties, new double[] {1, -1, 2, 3, -3, NZ, INF, NAN},
        (sd, x) -> sd.math().round(x[0]));
    elementwise(c, "rint", "rint", FLOATS, ties, new double[] {0, NZ, 2, 2, -2, NZ, INF, NAN},
        (sd, x) -> new Rint(sd, x[0], false).outputVariable());
    // TRUNC: native Mod is d1 - trunc(d1 / d2) * d2 (ops.h Mod).
    elementwise(c, "trunc", "mod", FLOATS, new double[][] {{7, -7, 7, -7, 5.5, -5.5}, {3, 3, -3, -3, 2, 2}},
        new double[] {1, -1, 1, -1, 1.5, -1.5}, (sd, x) -> sd.math().mod(x[0], x[1]));
    elementwise(c, "trunc", "mod", INTEGERS, new double[][] {{7, 9, 100, 8}, {3, 4, 7, 8}},
        new double[] {1, 1, 2, 0}, (sd, x) -> sd.math().mod(x[0], x[1]));
    // REMAINDER: IEEE remainder, the quotient rounded to nearest, ties to even.
    elementwise(c, "remainder", "remainder", FLOATS, new double[][] {{7, 8, 7.5, -7, 6}, {3, 3, 3, 3, 4}},
        new double[] {1, -1, 1.5, -1, -2}, (sd, x) -> new RemainderOp(sd, x[0], x[1]).outputVariable());
    // sd_expm1 clamps to [-88, 88]: -inf gives expm1(-88), which is -1 in every float storage.
    elementwise(c, "expm1", "expm1", FLOATS, new double[][] {{0, NZ, -INF, NAN}},
        new double[] {0, NZ, -1, NAN}, (sd, x) -> sd.math().expm1(x[0]));
    // log1p(-1) is log(SD_EPSILON) natively (p_log never returns -inf), so it is not tabled.
    elementwise(c, "log1p", "log1p", FLOATS, new double[][] {{0, NZ, INF, NAN, -2}},
        new double[] {0, NZ, INF, NAN, NAN}, (sd, x) -> sd.math().log1p(x[0]));
    elementwise(c, "tan", "tan", FLOATS, new double[][] {{0, NZ, INF, NAN}},
        new double[] {0, NZ, NAN, NAN}, (sd, x) -> sd.math().tan(x[0]));
    elementwise(c, "asin", "asin", FLOATS, new double[][] {{0, NZ, 2, -2, NAN}},
        new double[] {0, NZ, NAN, NAN, NAN}, (sd, x) -> sd.math().asin(x[0]));
    elementwise(c, "acos", "acos", FLOATS, new double[][] {{1, 2, NAN}},
        new double[] {0, NAN, NAN}, (sd, x) -> sd.math().acos(x[0]));
    elementwise(c, "atan", "atan", FLOATS, new double[][] {{0, NZ, INF, -INF, NAN}},
        new double[] {0, NZ, Math.PI / 2, -Math.PI / 2, NAN}, (sd, x) -> sd.math().atan(x[0]));
    elementwise(c, "atan2", "atan2", FLOATS, new double[][] {{0, NZ, 0, NZ, 1, NAN}, {1, 1, -1, -1, 0, 1}},
        new double[] {0, NZ, Math.PI, -Math.PI, Math.PI / 2, NAN}, (sd, x) -> sd.math().atan2(x[0], x[1]));
    elementwise(c, "sinh", "sinh", FLOATS, new double[][] {{0, NZ, INF, -INF, NAN}},
        new double[] {0, NZ, INF, -INF, NAN}, (sd, x) -> sd.math().sinh(x[0]));
    elementwise(c, "cosh", "cosh", FLOATS, new double[][] {{0, NZ, INF, -INF, NAN}},
        new double[] {1, 1, INF, INF, NAN}, (sd, x) -> sd.math().cosh(x[0]));
    elementwise(c, "asinh", "asinh", FLOATS, new double[][] {{0, NZ, INF, -INF, NAN}},
        new double[] {0, NZ, INF, -INF, NAN}, (sd, x) -> sd.math().asinh(x[0]));
    elementwise(c, "acosh", "acosh", FLOATS, new double[][] {{1, 0.5, INF, NAN}},
        new double[] {0, NAN, INF, NAN}, (sd, x) -> sd.math().acosh(x[0]));
    elementwise(c, "atanh", "atanh", FLOATS, new double[][] {{0, NZ, 1, -1, 2, NAN}},
        new double[] {0, NZ, INF, -INF, NAN, NAN}, (sd, x) -> sd.math().atanh(x[0]));

    // No closed form: native-defined.
    DataType[] narrow = {DataType.FLOAT, DataType.HALF, DataType.BFLOAT16};
    // EXP_SCALED: sinh/cosh near the float overflow edge, where exp(|x|) alone overflows.
    nativeElementwise(c, "exp_scaled", "sinh", narrow, new double[][] {{89, -89, 88.5, 10}}, (sd, x) -> sd.math().sinh(x[0]));
    nativeElementwise(c, "exp_scaled", "cosh", narrow, new double[][] {{89, -89, 88.5, 10}}, (sd, x) -> sd.math().cosh(x[0]));
    // STORAGE_ROUND: a float result rounded to its narrow storage.
    nativeElementwise(c, "storage_round", "tanh", new DataType[] {DataType.HALF, DataType.BFLOAT16},
        new double[][] {{0.5, -0.3, 1.7, 0.01}}, (sd, x) -> sd.math().tanh(x[0]));
    // FMA: the composed libm bodies (sin's polynomial, KernelExprMath.h) contract through it.
    nativeElementwise(c, "fma", "sin", new DataType[] {DataType.FLOAT, DataType.DOUBLE},
        new double[][] {{0.3, 1.7, -2.9, 100.25, 1e5, -0.001}}, (sd, x) -> sd.math().sin(x[0]));
    nativeElementwise(c, "lgamma", "lgamma", FLOATS, new double[][] {{0.5, 1, 2.5, 10, -0.5, 3, 1e-3, 100}},
        (sd, x) -> sd.math().lgamma(x[0]));
    nativeElementwise(c, "digamma", "digamma", FLOATS, new double[][] {{1, 0.5, 2.5, 10, -0.5, 3, 25, 4.75}},
        (sd, x) -> sd.math().digamma(x[0]));
    nativeElementwise(c, "polygamma", "polygamma", FLOATS, new double[][] {{1, 2, 1, 3}, {0.5, 1, 2.5, 4}},
        (sd, x) -> sd.math().polygamma(x[0], x[1]));
    // IGAMMA/IGAMMAC compose into the masked BOUNDED_LOOP (LOOP_CARRIED / LOOP_RESULT).
    double[][] gammaArgs = {{0.5, 1, 2, 5, 3}, {0.5, 1, 3, 2, 30}};
    for (String primitive : new String[] {"igamma", "bounded_loop", "loop_carried", "loop_result"}) {
      nativeElementwise(c, primitive, "igamma", FLOATS, gammaArgs, (sd, x) -> byName(sd, "igamma", x[0].dataType(), x));
    }
    nativeElementwise(c, "igammac", "igammac", FLOATS, gammaArgs, (sd, x) -> byName(sd, "igammac", x[0].dataType(), x));

    // ROTL/ROTR: the top bit rotates around (a shift would drop it).
    for (DataType t : INTEGERS) {
      double top = isUnsigned(t) ? Math.pow(2, t.width() * 8 - 1) : -Math.pow(2, t.width() * 8 - 1);
      c.add(new Case("EXPR", "rotl", "cyclic_shift_bits", t, new DataType[] {t, t}, shapes(2, 4),
          new double[][] {{1, top, 3, 0}, {1, 1, 2, 5}}, t, new double[] {2, 1, 12, 0},
          (sd, x) -> new CyclicShiftBits(sd, x[0], x[1]).outputVariable()));
      c.add(new Case("EXPR", "rotr", "cyclic_rshift_bits", t, new DataType[] {t, t}, shapes(2, 4),
          new double[][] {{2, 1, 12, 0}, {1, 1, 2, 5}}, t, new double[] {1, top, 3, 0},
          (sd, x) -> new CyclicRShiftBits(sd, x[0], x[1]).outputVariable()));
    }

    // INPUT_SHIFTED: cross reads its operands at (last index + k) mod 3.
    for (DataType t : concat(FLOATS, SIGNED)) {
      c.add(new Case("EXPR", "input_shifted", "cross", t, new DataType[] {t, t}, shapes(2, 3),
          new double[][] {{1, 2, 3}, {4, 5, 6}}, t, new double[] {-3, 6, -3}, (sd, x) -> sd.math().cross(x[0], x[1])));
    }

    // TRUTH: native truthiness -- NaN and every subnormal are true, +-0 false.
    c.add(new Case("EXPR", "truth", "cast", DataType.FLOAT, new DataType[] {DataType.FLOAT}, shapes(1, 6),
        new double[][] {{0, NZ, NAN, Float.MIN_VALUE, -3, INF}}, DataType.BOOL, new double[] {0, 0, 1, 1, 1, 1},
        (sd, x) -> x[0].castTo(DataType.BOOL)));
    c.add(new Case("EXPR", "truth", "cast", DataType.DOUBLE, new DataType[] {DataType.DOUBLE}, shapes(1, 6),
        new double[][] {{0, NZ, NAN, Double.MIN_VALUE, -3, INF}}, DataType.BOOL, new double[] {0, 0, 1, 1, 1, 1},
        (sd, x) -> x[0].castTo(DataType.BOOL)));
    for (DataType t : INTEGERS) {
      c.add(new Case("EXPR", "truth", "cast", t, new DataType[] {t}, shapes(1, 4), new double[][] {{0, 1, 7, 0}},
          DataType.BOOL, new double[] {0, 1, 1, 0}, (sd, x) -> x[0].castTo(DataType.BOOL)));
    }

    // OUTPUT_COORD: affine_grid's identity theta at H = W = 2 (align_corners false) is the pixel
    // centres (2i + 1) / 2 - 1. INPUT_GATHER: grid_sample reads the image at those coordinates.
    for (DataType t : FLOATS) {
      c.add(new Case("EXPR", "output_coord", "affine_grid", t, new DataType[] {t, DataType.INT},
          new long[][] {{1, 2, 3}, {4}}, new double[][] {{1, 0, 0, 0, 1, 0}, {1, 1, 2, 2}}, t,
          new double[] {-0.5, -0.5, 0.5, -0.5, -0.5, 0.5, 0.5, 0.5},
          (sd, x) -> new AffineGrid(sd, x[0], x[1]).outputVariable()));
      c.add(new Case("EXPR", "input_gather", "grid_sample", t, new DataType[] {t, t},
          new long[][] {{1, 1, 2, 2}, {1, 1, 2, 2}}, new double[][] {{1, 2, 3, 4}, {0, 0, -0.5, -0.5}}, t,
          new double[] {2.5, 1}, (sd, x) -> new GridSample(sd, x[0], x[1]).outputVariable()));
    }

    // MUL_HI / POSITION_WORD: the Philox counter-based RNG (seeded identically for every run).
    for (String primitive : new String[] {"mul_hi", "position_word"}) {
      c.add(new Case("EXPR", primitive, "random_uniform", DataType.FLOAT, new DataType[0], new long[0][],
          new double[0][], DataType.FLOAT, null, (sd, x) -> sd.random().uniform(0.0, 1.0, DataType.FLOAT, 16)));
    }

    // WORDS_TO_64: randomuniform over LONG joins its exact word result into the 64-bit storage
    // (wideIntegerRandomUniformProgram); a span past 2^53 exercises the rounded span. HIGH_WORD_64: the same with
    // tensor bounds, whose words are read from the LONG inputs. The expectation is native's own output.
    c.add(new Case("EXPR", "words_to_64", "randomuniform", DataType.LONG, new DataType[0], new long[0][],
        new double[0][], DataType.LONG, null,
        (sd, x) -> new DistributionUniform(sd, sd.constant(Nd4j.createFromArray(16L)), -5.0, 1.0e17, DataType.LONG)
            .outputVariable()));
    c.add(new Case("EXPR", "high_word_64", "randomuniform", DataType.LONG, new DataType[] {DataType.LONG, DataType.LONG},
        new long[][] {{1}, {1}}, new double[][] {{-7}, {3.0e12}}, DataType.LONG, null,
        (sd, x) -> new TensorBoundUniform(sd, sd.constant(Nd4j.createFromArray(16L)), x[0], x[1], DataType.LONG)
            .outputVariable()));

    // FAST_EXP / FAST_EXP_APPROX: authored in softmax where the native build uses flashExp (CUDA).
    for (String primitive : new String[] {"fast_exp", "fast_exp_approx"}) {
      for (DataType t : FLOATS) {
        c.add(new Case("EXPR", primitive, "softmax", t, new DataType[] {t}, new long[][] {{2, 4}},
            new double[][] {{1, 2, 3, 4, -1, 0, 1, 20}}, t, null, (sd, x) -> sd.nn().softmax(x[0], -1)));
      }
    }

    // SQRT_SEED: the lane's own square root with no rounding promise. No row body states it: SQRT is composed over
    // it (composeRoundedSqrt) on a lane whose native root is not correctly rounded, so the sqrt row carries it there.
    sqrtSeedRows(c);

    // LOG10: a_weighting's 20 * log10(ra) + 2 over a DOUBLE ra (KernelSpecRowsAU.cpp). Native's own output is the
    // expectation (the libm log10 inside aWeighting_), so every lane is held to it. The frequencies sit on both sides
    // of each pole of the filter (20.6, 107.7, 737.9, 12194 Hz), and 0 takes the den <= 1e-30 branch (-100).
    nativeElementwise(c, "log10", "a_weighting", FLOATS,
        new double[][] {{0, 1, 10, 20.6, 100, 107.7, 737.9, 1000, 4000, 12194, 20000}},
        (sd, x) -> new AWeighting(sd, x[0]).outputVariable());

    // INPUT_LAST_AXIS_AT: crelu reads x at the output's own coordinates with the last axis replaced by j mod C
    // (KernelSpecRowsM2.cpp). Rank 2, [2, 4] -> [2, 8]: the first half is relu(x), the second relu(-x); a negative,
    // a positive, a signed zero and a NaN in each row. The expectation is native's own output.
    for (DataType t : FLOATS) {
      c.add(new Case("EXPR", "input_last_axis_at", "crelu", t, new DataType[] {t}, new long[][] {{2, 4}},
          new double[][] {{-2, 3, NZ, NAN, 0.5, -0.25, INF, -INF}}, t, null,
          (sd, x) -> new CReLU(sd, x[0]).outputVariable()));
      // OUTPUT_EXTENT: crelu_bp's second-half read is j + OUTPUT_EXTENT(-1), the output's own last extent C
      // (KernelSpecRowsM2.cpp). x [2, 4] and the gradient of the doubled output [2, 8]: each gradient element is
      // gradO[j] where x > 0 minus gradO[j + 4] where x < 0, so a lane that reads the wrong extent answers another
      // gradient. The expectation is native's own output.
      c.add(new Case("EXPR", "output_extent", "crelu_bp", t, new DataType[] {t, t}, new long[][] {{2, 4}, {2, 8}},
          new double[][] {{-2, 3, 0, 0.5, 1, -1, 2, -0.5},
              {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}}, t, null,
          (sd, x) -> new CReluBp(sd, x[0], x[1]).outputVariable()));
    }

    // ARG_PARAM / SCALAR_INTEGRAL: tri's diagonal is INT_ARG(2), an ARG_PARAM leaf (KernelSpecOpTable.cpp tri) that the
    // central restatement binds as SCALAR_INTEGRAL slot 0 (RowDispatchSelect.cpp resolveCallScalars), a runtime
    // argument of the lane's kernel. [3, 4] at k = 1: out[r][c] = c <= r + 1, so a lane that reads k as 0 or keeps a
    // baked value answers another triangle. No tensor input; the expectation is native's own output.
    for (DataType t : FLOATS) {
      for (String primitive : new String[] {"arg_param", "scalar_integral"}) {
        c.add(new Case("EXPR", primitive, "tri", t, new DataType[0], new long[0][], new double[0][], t, null,
            (sd, x) -> new Tri(sd, t, 3, 4, 1).outputVariable()));
      }
    }

    // INPUT_EXTENT: matrix_diag_part reads the input's own last two extents M and N (KernelSpecOpTable.cpp
    // matrix_diag_part), at b * M * N + j * (N + 1) of the input's C-order stream. [2, 3, 4] (M < N) reads positions 0, 5,
    // 10, 12, 17, 22; [2, 4, 3] (M > N) reads 0, 4, 8, 12, 16, 20. So a lane that swaps M and N, or reads the output's
    // extent, answers other elements. The diagonals hold -0, NaN and +inf, so the gather is checked bit-exact. The
    // expectation is native's own output.
    for (DataType t : FLOATS) {
      c.add(new Case("EXPR", "input_extent", "matrix_diag_part", t, new DataType[] {t}, new long[][] {{2, 3, 4}},
          new double[][] {{NZ, 2, 3, 4, 5, NAN, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, INF, 24}},
          t, null, (sd, x) -> new MatrixDiagPart(sd, x[0], false).outputVariable()));
      c.add(new Case("EXPR", "input_extent", "matrix_diag_part", t, new DataType[] {t}, new long[][] {{2, 4, 3}},
          new double[][] {{NZ, 2, 3, 4, NAN, 6, 7, 8, INF, 10, 11, 12, 13, 14, 15, 16, -17, 18, 19, 20, 21, 22, 23, 24}},
          t, null, (sd, x) -> new MatrixDiagPart(sd, x[0], false).outputVariable()));
    }
  }

  /**
   * EXPR/sqrt_seed, through the registered {@code sqrt} row ({@code transform_float/Sqrt},
   * KernelSpecFusedMembers.cpp). The seed is authored by {@code composeRoundedSqrt} (KernelExprMath.cpp) alone,
   * which builds the correctly rounded {@code SQRT} over it for a lane whose own square root promises no rounding
   * (the SPIR-V {@code Sqrt} of Vulkan and Level Zero, observed one ulp low for sqrt(5.0f)). A row therefore
   * reaches the seed only through {@code SQRT}, and only on a lane that composes {@code SQRT}; a lane that maps
   * {@code SQRT} builds no seed, and {@link #primitiveNotEmitted} leaves its cell unverified for the primitive
   * with the primitives it did reach named.
   *
   * <p>Two rows per float storage. The first states the radicands whose root is a closed form in every storage:
   * the classes the composition hands back to the seed unchanged (both zeros, both infinities, NaN, negatives)
   * and the squares and powers of four the narrowest storages hold. The second is native-defined and spans what
   * the composition branches on ({@link #sqrtSeedRadicands}).
   */
  private static void sqrtSeedRows(List<Case> c) {
    double[][] exact = {{0, NZ, INF, -INF, NAN, -1, -0.25, 1, 4, 9, 0.25, 25, 49, 121, 225, 0x1p-14, 0x1p14}};
    double[] roots = {0, NZ, INF, NAN, NAN, NAN, NAN, 1, 2, 3, 0.5, 5, 7, 11, 15, 0x1p-7, 0x1p7};
    elementwise(c, "sqrt_seed", "sqrt", FLOATS, exact, roots, (sd, x) -> sd.math().sqrt(x[0]));
    for (DataType t : FLOATS) {
      nativeElementwise(c, "sqrt_seed", "sqrt", new DataType[] {t}, new double[][] {sqrtSeedRadicands(t)},
          (sd, x) -> sd.math().sqrt(x[0]));
    }
  }

  /**
   * The radicands of the native-defined {@code sqrt_seed} row at storage {@code t}, one value per class
   * {@code composeRoundedSqrt} (KernelExprMath.cpp) decides differently:
   * <ul>
   *   <li>the classes it hands back to the seed unchanged: zeros, infinities, NaN, negatives (the subnormal
   *       and the largest negative included);</li>
   *   <li>the subnormals, which it compares as they are: a device that flushes them reads zero;</li>
   *   <li>both ends of the normal range;</li>
   *   <li>its scaling thresholds, 2^-60 and 2^60 at a 32-bit compute width and 2^-500 and 2^500 at 64 bits, the
   *       stored value on each side of each, and radicands well past them whose mantissa is not one (half holds
   *       no value that far out);</li>
   *   <li>the stored neighbours of 1, 2, 3, 5 and 9, whose correctly rounded roots sit nearest a midpoint of two
   *       stored values, where a seed an ulp off decides the rounding wrongly;</li>
   *   <li>the corpus the lane probe isolates the root with (KernelPrimitiveConformance.cpp, LEAF_SQRT): small
   *       integers, 0.1, 0.7, 1.9, 123.456 and values spread across the storage's decades.</li>
   * </ul>
   * Every value is a plain double: the row feeds them to native and to each lane through the same cast to {@code
   * t}, so a value the storage cannot hold is the same stored value on both sides.
   */
  private static double[] sqrtSeedRadicands(DataType t) {
    final int fraction;
    final int minExponent;
    final int maxExponent;
    final int scaleExponent;
    switch (t) {
      case DOUBLE:
        fraction = 52;
        minExponent = -1022;
        maxExponent = 1023;
        scaleExponent = 500;
        break;
      case FLOAT:
        fraction = 23;
        minExponent = -126;
        maxExponent = 127;
        scaleExponent = 60;
        break;
      case HALF:
        fraction = 10;
        minExponent = -14;
        maxExponent = 15;
        scaleExponent = 0;
        break;
      case BFLOAT16:
        fraction = 7;
        minExponent = -126;
        maxExponent = 127;
        scaleExponent = 60;
        break;
      default:
        throw new IllegalArgumentException("no sqrt_seed radicands at " + t);
    }
    final double minNormal = Math.scalb(1.0, minExponent);
    final double minSubnormal = Math.scalb(minNormal, -fraction);
    final double maxFinite = Math.scalb(2.0 - Math.scalb(1.0, -fraction), maxExponent);
    // The factors from a power of two to the stored value just above it and just below it.
    final double above = 1.0 + Math.scalb(1.0, -fraction);
    final double below = 1.0 - Math.scalb(1.0, -fraction - 1);
    List<Double> v = new ArrayList<>();
    Collections.addAll(v, 0.0, NZ, INF, -INF, NAN, -1.0, -minSubnormal, -maxFinite);
    Collections.addAll(v, minSubnormal, minNormal / 2, minNormal - minSubnormal);
    Collections.addAll(v, minNormal, minNormal * above, maxFinite - Math.scalb(1.0, maxExponent - fraction), maxFinite);
    if (scaleExponent > 0) {
      for (int side = -1; side <= 1; side += 2) {
        final double threshold = Math.scalb(1.0, side * scaleExponent);
        Collections.addAll(v, threshold * below, threshold, threshold * above,
            Math.scalb(1.0, side * (scaleExponent + 1)), 5 * Math.scalb(1.0, side * (scaleExponent + 10)));
      }
    }
    for (double base : new double[] {1, 2, 3, 5, 9}) {
      final int exponent = Math.getExponent(base);
      final double spacing = Math.scalb(1.0, exponent - fraction);
      final boolean power = base == Math.scalb(1.0, exponent);
      Collections.addAll(v, base + spacing, base - (power ? spacing / 2 : spacing));
    }
    Collections.addAll(v, 2.0, 3.0, 0.5, 5.0, 7.0, 10.0, 0.1, 0.7, 1.9, 4.0, 123.456);
    final int decades = (int) (maxExponent * Math.log10(2.0));
    Collections.addAll(v, Math.pow(10, -decades), Math.pow(10, -(decades / 2)), Math.pow(10, decades / 2),
        Math.pow(10, decades), 3 * Math.pow(10, decades));
    return v.stream().mapToDouble(Double::doubleValue).toArray();
  }

  /** The TensorOps beyond the core table, each through a registered op whose program requires it. */
  private static void remainingTensorPrimitives(List<Case> c) {
    for (DataType t : FLOATS) {
      // WIDEN / NARROW / READ: mergeadd reads every input, widens to its accumulator and narrows back.
      for (String token : new String[] {"WIDEN", "NARROW", "READ"}) {
        c.add(new Case("TENSOR", token, "mergeadd", t, new DataType[] {t, t, t}, shapes(3, 4),
            new double[][] {{1, 2, 3, 4}, {10, 20, 30, 40}, {100, 200, 300, 400}}, t, new double[] {111, 222, 333, 444},
            (sd, x) -> byName(sd, "mergeadd", t, x)));
      }
      // HALVES / BELOW / SELECT: reduce_sum_bp broadcasts gradO back over the reduced axis.
      for (String token : new String[] {"HALVES", "BELOW", "SELECT"}) {
        c.add(new Case("TENSOR", token, "reduce_sum_bp", t, new DataType[] {t, t}, new long[][] {{2, 3}, {3}},
            new double[][] {{9, 9, 9, 9, 9, 9}, {1, 2, 3}}, t, new double[] {1, 2, 3, 1, 2, 3},
            (sd, x) -> {
              DynamicCustomOp op = byNameOp(sd, "reduce_sum_bp", t, x);
              op.addIArgument(0);
              return op.outputVariables()[0];
            }));
      }
      // PREFIX: a strict leading-prefix read.
      c.add(new Case("TENSOR", "PREFIX", "strided_slice", t, new DataType[] {t}, new long[][] {{4}},
          new double[][] {{1, 2, 3, 4}}, t, new double[] {1, 2}, (sd, x) -> x[0].get(SDIndex.interval(0, 2))));
      // POSITIONS: conv2d's GEMM lowering reads the patch positions (ConvolutionGemmTemplates.h).
      c.add(new Case("TENSOR", "POSITIONS", "conv2d", t, new DataType[] {t, t}, new long[][] {{1, 1, 2, 2}, {1, 1, 1, 1}},
          new double[][] {{1, 2, 3, 4}, {2}}, t, new double[] {2, 4, 6, 8},
          (sd, x) -> sd.cnn().conv2d(x[0], x[1], Conv2DConfig.builder().kH(1).kW(1).build())));
      // IOTA: range's arithmetic sequence.
      c.add(new Case("TENSOR", "IOTA", "range", t, new DataType[] {t, t, t}, new long[][] {{}, {}, {}},
          new double[][] {{0}, {5}, {1}}, t, new double[] {0, 1, 2, 3, 4}, (sd, x) -> byName(sd, "range", t, x)));
      // OFFSET / IOTA with no index read: position programs whose controls are arguments, so they need no TAKE. A
      // lane that expands OFFSET from its IOTA (oneDNN Graph: f32 positions below 2^24) builds them whole: range
      // with start / limit / delta as arguments, and eye's identity from its row == column compare.
      c.add(new Case("TENSOR", "OFFSET", "range_args", t, new DataType[0], new long[0][], new double[0][], t,
          new double[] {0, 1, 2, 3, 4}, (sd, x) -> sd.range(0, 5, 1, t)));
      c.add(new Case("TENSOR", "IOTA", "eye", t, new DataType[0], new long[0][], new double[0][], t,
          new double[] {1, 0, 0, 0, 1, 0, 0, 0, 1}, (sd, x) -> sd.math().eye(3, 3, t)));
      // FILL: the Bernoulli draw fills its output from the seeded generator.
      c.add(new Case("TENSOR", "FILL", "random_bernoulli", t, new DataType[0], new long[0][], new double[0][], t, null,
          (sd, x) -> sd.random().bernoulli(0.5, t, 16)));
      // PAD: a lane that expands REDUCE presents a reduced axis that is no power of two (6) padded to the
      // width its fold takes (8). Native-defined.
      c.add(new Case("TENSOR", "PAD", "reduce_sum", t, new DataType[] {t}, new long[][] {{6}},
          new double[][] {ramp(6, 12)}, t, null, (sd, x) -> x[0].sum()));
      // HALVING_LOOP: 300-wide rows fold through a multi-level block tree, which a lane that loops a tree's
      // levels folds in one HALVING_LOOP per tier; 300 = 256 + 44 also ends in a partial chunk, the streamed
      // fold's last LOOP round. Native-defined, so the loop must keep native's association bit for bit.
      c.add(new Case("TENSOR", "HALVING_LOOP", "reduce_sum", t, new DataType[] {t}, new long[][] {{3, 300}},
          new double[][] {ramp(900, 11)}, t, null, (sd, x) -> x[0].sum(1)));
      // WINDOW / TREE_FOLD: lrn folds each channel's own clipped window (depth 2 over 6 channels clips at both
      // edges) through the declared serial fold.
      for (String token : new String[] {"WINDOW", "TREE_FOLD"}) {
        c.add(new Case("TENSOR", token, "lrn", t, new DataType[] {t}, new long[][] {{1, 6, 2, 2}},
            new double[][] {ramp(24, 13)}, t, null,
            (sd, x) -> sd.cnn().localResponseNormalization(x[0],
                LocalResponseNormalizationConfig.builder().alpha(1.0).beta(0.75).bias(1.0).depth(2).build())));
      }
      // GATHER_ROW: distillation_kl_loss's hard-label term reads one data-chosen class per row; 6 classes are
      // no power of two, so the class tree's tail is folded too.
      c.add(new Case("TENSOR", "GATHER_ROW", "distillation_kl_loss", t, new DataType[] {t, t, DataType.LONG},
          new long[][] {{4, 6}, {4, 6}, {4}}, new double[][] {ramp(24, 14), ramp(24, 15), {2, 5, 0, 3}}, t, null,
          (sd, x) -> new DistillationKLLoss(sd, x[0], x[1], x[2], 4.0, 0.5).outputVariable()));
      // CLASS_POSITION: the gradient names each element's hard-label target by its own class position.
      c.add(new Case("TENSOR", "CLASS_POSITION", "distillation_kl_loss_grad", t, new DataType[] {t, t, DataType.LONG},
          new long[][] {{4, 6}, {4, 6}, {4}}, new double[][] {ramp(24, 16), ramp(24, 17), {2, 5, 0, 3}}, t, null,
          (sd, x) -> new DistillationKLLossBp(sd, x[0], x[1], x[2], 4.0, 0.5).outputVariables()[0]));
    }
    // PRECEDES: FirstIndex's first-match fold.
    for (DataType t : concat(FLOATS, INTEGERS)) {
      c.add(new Case("TENSOR", "PRECEDES", "first_index", t, new DataType[] {t}, new long[][] {{5}},
          new double[][] {{1, 5, 3, 7, 2}}, DataType.LONG, new double[] {1},
          (sd, x) -> new FirstIndex(sd, x[0], Conditions.greaterThan(2.0), false, 0).outputVariable()));
    }
  }

  // ── StableHLO verification rows: U1 / U3 (ADR 0072, PJRT CPU oracle) ──────

  /**
   * U1 (ks-audit-mlx-stablehlo.md section 11): abs, negate and power over the unsigned storages, UINT8 through UINT64.
   * StableHLO types {@code stablehlo.abs} over signed integers, floats and complex only, so an emitter that writes it
   * on a {@code ui8..ui64} tensor does not type-check, while {@code stablehlo.negate} and {@code stablehlo.power} are
   * valid over every integer type. Only a real PJRT compile decides that, so on the PJRT CPU oracle these rows are the
   * executable answer; on every other lane they are the same closed forms. abs of an unsigned value is the value;
   * negate wraps modulo 2^bits (UINT64 is a native-defined WIDE row, because 2^64 - x is not a double). Power over the
   * unsigned storages is not repeated here: {@link #integralPromotionRows} already tabulates {@code pow} at every
   * integer width, UINT8 through UINT64 included, with native's own output, and the oracle runs those rows unchanged.
   */
  private static void unsignedStablehloRows(List<Case> c) {
    elementwise(c, "abs", "abs", UNSIGNED, new double[][] {{1, 2, 0, 5}}, new double[] {1, 2, 0, 5},
        (sd, x) -> sd.math().abs(x[0]));
    for (DataType t : UNSIGNED) {
      if (t == DataType.UINT64) continue;
      double modulus = Math.pow(2, t.width() * 8);
      double[] x = {1, 2, 0, 5};
      double[] negated = new double[x.length];
      for (int i = 0; i < x.length; i++) negated[i] = (modulus - x[i]) % modulus;
      c.add(new Case("EXPR", "neg", "neg", t, new DataType[] {t}, shapes(1, x.length), new double[][] {x}, t, negated,
          (sd, v) -> sd.math().neg(v[0])));
    }
    // 2^64 - 1 and 2^63 as UINT64 bits: values no double holds, compared bit for bit against native.
    long[] wide = {1, 2, 0, 5, -1L, Long.MIN_VALUE};
    c.add(wideRow("neg", DataType.UINT64, new long[][] {wide}, DataType.UINT64, (sd, x) -> sd.math().neg(x[0])));
    c.add(wideRow("abs", DataType.UINT64, new long[][] {wide}, DataType.UINT64, (sd, x) -> sd.math().abs(x[0])));
  }

  /**
   * U3 (ks-audit-mlx-stablehlo.md section 11): the passes that ACCUMULATE IN DOUBLE. A reduction's partial sums are
   * only right when held to 53 bits: {@code 1e9 + 1} is exact in a double and rounds to {@code 1e9} in a float, so a
   * lane that rounds a DOUBLE array to float32 or accumulates a FLOAT variance in float fails these rows, while a
   * lane that declines the row at admission skips it through its own census cause (the census is the answer to
   * "which StableHLO rows decline for DOUBLE-accumulating passes"). The StableHLO lane realizes DOUBLE only as the
   * exact soft binary64 legalization (FP64_SOFT_EXACT, ADR-0184: the 64-bit pattern in a ui64 tensor), so on the PJRT
   * CPU oracle these rows hold that legalization, and the accumulation scopes that reach it, to the exact answer. The
   * closed forms are exact in double, in every summation order. {@code reduce_variance} / {@code reduce_stdev} accumulate n, mean
   * and M2 in double for every storage type (SummaryStatsData, KernelSpecPilots.cpp), so their FLOAT/HALF/BFLOAT16
   * rows are native-defined: native rounds once at the end, a float accumulator rounds at every step.
   */
  private static void doubleAccumulationRows(List<Case> c) {
    double[] cancel = {1e9, 1, -1e9, 1, 1e9, 1, -1e9, 1};
    DataType[] doubles = {DataType.DOUBLE};
    long[][] cancelShape = {{cancel.length}};
    c.add(new Case("U3", "REDUCE.cancel", "reduce_sum", DataType.DOUBLE, doubles, cancelShape, new double[][] {cancel},
        DataType.DOUBLE, new double[] {4}, (sd, x) -> x[0].sum()));
    c.add(new Case("U3", "REDUCE.cancel", "reduce_mean", DataType.DOUBLE, doubles, cancelShape,
        new double[][] {cancel}, DataType.DOUBLE, new double[] {0.5}, (sd, x) -> x[0].mean()));
    for (DataType t : FLOATS) {
      c.add(new Case("U3", "REDUCE.variance", "reduce_variance", t, new DataType[] {t}, new long[][] {{3, 1025}},
          new double[][] {ramp(3 * 1025, 8)}, t, null, (sd, x) -> sd.variance(x[0], false, 1)));
      c.add(new Case("U3", "REDUCE.stdev", "reduce_stdev", t, new DataType[] {t}, new long[][] {{3, 1025}},
          new double[][] {ramp(3 * 1025, 9)}, t, null, (sd, x) -> sd.standardDeviation(x[0], false, 1)));
    }
  }

  /** randomuniform with tensor bounds: min and max are element 0 of inputs 1 and 2, in the output's dtype. */
  private static final class TensorBoundUniform extends DynamicCustomOp {
    private final DataType dtype;

    TensorBoundUniform(SameDiff sd, SDVariable shape, SDVariable min, SDVariable max, DataType dtype) {
      super("randomuniform", sd, new SDVariable[] {shape, min, max});
      this.dtype = dtype;
      addDArgument(dtype);
      addIArgument(dtype.toInt());
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputs) {
      return Collections.singletonList(dtype);
    }
  }

  /**
   * Writes the native reference receipt of every native-defined row ({@link NativeReferenceReceipt}). It is a
   * producer, not a check: run it once under {@code nd4j-native} with
   * {@code -Dkernel.primitive.nativeReceipt=<file>} (for example
   * {@code -Dtest=KernelPrimitiveValueTest#writeNativeReferenceReceipt}), then pass the same property to the
   * TPU-artifact run (the PJRT CPU oracle or a TPU), which has no libnd4j CPU kernels of its own and holds its
   * lane to those values. It skips when no receipt path is set or when the active artifact is not libnd4j's CPU
   * (so a consumer JVM given the same property is untouched), and it refuses to write from any other producer.
   */
  @Test
  @Tag("fast")
  public void writeNativeReferenceReceipt() throws IOException {
    Optional<Path> target = NativeReferenceReceipt.configuredPath();
    assumeTrue(target.isPresent(), "set -D" + NativeReferenceReceipt.PROPERTY
        + "=<file> to write the native reference receipt (producer: -Dbackend.artifactId=nd4j-native)");
    assumeTrue(NativeReferenceReceipt.CPU_BACKEND.equals(Nd4j.getBackend().getClass().getName())
            && Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.NATIVE_CPU,
        "the native reference receipt is produced only by libnd4j's CPU kernels (nd4j-native); active backend: "
            + Nd4j.getBackend().getClass().getName() + " / " + Nd4j.getExecutioner().type());
    Map<String, NativeReferenceReceipt.Entry> entries = new TreeMap<>();
    for (Case c : cases()) {
      if (c.expected != null) continue;
      Case reference = c.contiguous();
      try {
        expectedOf(reference);
      } catch (RuntimeException failure) {
        throw new AssertionError("native could not produce the reference of " + c.label(NATIVE) + ": " + failure, failure);
      }
      String key = reference.cacheKey(NATIVE);
      entries.put(key, new NativeReferenceReceipt.Entry(NATIVE_TYPES.get(key), NATIVE_VALUES.get(key),
          NATIVE_LONGS.get(key)));
    }
    NativeReferenceReceipt.write(target.get(), entries, NativeReferenceReceipt.CPU_BACKEND,
        NativeReferenceReceipt.CPU_EXECUTIONER);
    System.out.println("KernelPrimitiveValueTest: wrote " + entries.size() + " native reference rows to " + target.get());
  }

  // ── Table helpers ─────────────────────────────────────────────────────────

  private static void elementwise(List<Case> c, String primitive, String op, DataType[] types, double[][] inputs,
                                  double[] expected, BiFunction<SameDiff, SDVariable[], SDVariable> build) {
    for (DataType t : types) {
      DataType[] in = new DataType[inputs.length];
      Arrays.fill(in, t);
      c.add(new Case("EXPR", primitive, op, t, in, shapes(inputs.length, expected.length), inputs, t, expected, build));
    }
  }

  /** A same-dtype elementwise row whose expectation is native's own output. */
  private static void nativeElementwise(List<Case> c, String primitive, String op, DataType[] types, double[][] inputs,
                                        BiFunction<SameDiff, SDVariable[], SDVariable> build) {
    for (DataType t : types) {
      DataType[] in = new DataType[inputs.length];
      Arrays.fill(in, t);
      c.add(new Case("EXPR", primitive, op, t, in, shapes(inputs.length, inputs[0].length), inputs, t, null, build));
    }
  }

  private static void predicate(List<Case> c, String primitive, String op, DataType[] types, double[][] inputs,
                                double[] expected, BiFunction<SameDiff, SDVariable[], SDVariable> build) {
    for (DataType t : types) {
      DataType[] in = new DataType[inputs.length];
      Arrays.fill(in, t);
      c.add(new Case("EXPR", primitive, op, t, in, shapes(inputs.length, expected.length), inputs, DataType.BOOL,
          expected, build));
    }
  }

  private static void convert(List<Case> c, DataType from, DataType to, double[] in, double[] expected) {
    c.add(new Case("EXPR", "convert", "cast", from, new DataType[] {from}, shapes(1, in.length), new double[][] {in},
        to, expected, (sd, x) -> x[0].castTo(to)));
  }

  private static long[][] shapes(int count, int length) {
    long[][] s = new long[count][];
    for (int i = 0; i < count; i++) s[i] = new long[] {length};
    return s;
  }

  private static DynamicCustomOp byNameOp(SameDiff sd, String opName, DataType outputType, SDVariable[] inputs) {
    List<DataType> outputTypes = Collections.singletonList(outputType);
    return new DynamicCustomOp(opName, sd, inputs, false) {
      @Override
      public List<DataType> calculateOutputDataTypes(List<DataType> inputTypes) {
        return outputTypes;
      }

      @Override
      public int getNumOutputs() {
        return 1;
      }
    };
  }

  private static SDVariable byName(SameDiff sd, String opName, DataType outputType, SDVariable[] inputs) {
    return byNameOp(sd, opName, outputType, inputs).outputVariables()[0];
  }

  private static boolean isUnsigned(DataType t) {
    return t == DataType.UBYTE || t == DataType.UINT16 || t == DataType.UINT32 || t == DataType.UINT64;
  }

  private static double[] reverseOf(double[] values) {
    double[] out = new double[values.length];
    for (int i = 0; i < values.length; i++) out[i] = values[values.length - 1 - i];
    return out;
  }

  private static long[] reverseOf(long[] values) {
    long[] out = new long[values.length];
    for (int i = 0; i < values.length; i++) out[i] = values[values.length - 1 - i];
    return out;
  }

  private static DataType[] concat(DataType[] a, DataType[] b) {
    DataType[] out = Arrays.copyOf(a, a.length + b.length);
    System.arraycopy(b, 0, out, a.length, b.length);
    return out;
  }

  // ── Cases ─────────────────────────────────────────────────────────────────

  static Stream<Object[]> primitiveValueCases() {
    List<Object[]> out = new ArrayList<>();
    for (Case c : cases()) {
      out.add(new Object[] {c.label(NATIVE), (Runnable) () -> runNative(c)});
      for (LaneUnderTest lane : LaneUnderTest.values()) {
        out.add(new Object[] {c.label(lane.coverageEngineName), (Runnable) () -> runOnLane(lane, c)});
      }
    }
    return out.stream();
  }

  @ParameterizedTest(name = "{0}")
  @MethodSource("primitiveValueCases")
  @Tag("fast")
  public void primitiveValue(String label, Runnable run) {
    System.out.println("KernelPrimitiveValueTest case: " + label);
    run.run();
  }

  // exprOpName (impl/KernelExpr.cpp) spells the six comparisons "lt"/"le"/"gt"/"ge"/"eq"/"ne"
  // while this table names them "cmp_lt"/... -- the ONLY primitives whose two spellings differ
  // (every other name below is byte-identical to its exprOpName/tensorOpName spelling). Mapping
  // them here keeps the expected universe below a pure read-back of the native enum-backed
  // export instead of a second hand-typed name list that would silently drift.
  private static final Map<String, String> NATIVE_PRIMITIVE_SPELLING = buildNativePrimitiveSpelling();

  private static Map<String, String> buildNativePrimitiveSpelling() {
    Map<String, String> aliases = new HashMap<>();
    for (String comparison : new String[] {"lt", "le", "gt", "ge", "eq", "ne"}) {
      aliases.put("cmp_" + comparison, comparison);
    }
    return aliases;
  }

  /**
   * The EXPR/TENSOR primitive universe from the native enum-backed export itself: every
   * {@code PRIMITIVE_DECL <lane> EXPR|TENSOR <name> <verdict>} name {@code
   * kernelSpecPrimitiveDeclarationReport()} declares (the report walks {@code kExprOpCount}/
   * {@code kTensorOpCount} ordinals directly, so a 101st enumerator appears here the moment it
   * is appended), plus each family's {@code PRIMITIVE_DECL_UNIVERSE <lane> <family> <count>}
   * count as a fail-closed cross-check that the deduplicated name set really is the whole enum.
   * Never a hand-written Java list.
   */
  private static Map<String, TreeSet<String>> nativePrimitiveUniverse() {
    final String report = Nd4j.getNativeOps().kernelSpecPrimitiveDeclarationReport();
    assertTrue(report != null && !report.isEmpty(), "kernelSpecPrimitiveDeclarationReport() returned nothing");
    final Map<String, TreeSet<String>> universe = new HashMap<>();
    universe.put("EXPR", new TreeSet<>());
    universe.put("TENSOR", new TreeSet<>());
    final Map<String, Integer> enumCounts = new HashMap<>();
    for (String line : report.split("\n")) {
      final Matcher universeLine = Pattern.compile("^PRIMITIVE_DECL_UNIVERSE \\S+ (EXPR|TENSOR) ([1-9][0-9]*)$").matcher(line);
      if (universeLine.matches()) {
        enumCounts.merge(universeLine.group(1), Integer.valueOf(universeLine.group(2)), Integer::max);
        continue;
      }
      final Matcher decl = Pattern.compile("^PRIMITIVE_DECL \\S+ (EXPR|TENSOR) (\\S+) \\S+$").matcher(line);
      if (decl.matches()) universe.get(decl.group(1)).add(decl.group(2));
    }
    for (Map.Entry<String, Integer> family : enumCounts.entrySet()) {
      assertEquals(family.getValue().intValue(), universe.get(family.getKey()).size(),
          family.getKey() + " primitive universe does not match the enum-backed declaration count "
              + "-- a lane declared duplicate or missing primitives");
    }
    assertEquals(2, enumCounts.size(), "no PRIMITIVE_DECL_UNIVERSE line was exported for both families");
    return universe;
  }

  /**
   * Primitives no registered row carries, each held to the transient lane probe tier instead of a
   * catalog value row: that tier ({@link KernelPrimitiveTransientLaneProbeTest}) executes the
   * primitive's own isolating row on every lane and bit-checks it against the reference lane. An
   * entry holds only while all of it is true -- the primitive is in the native universe, no Case
   * names it, and the native report declares its transient probe row -- and {@link
   * #tableCoversThePrimitives} fails by name the moment one stops, so an exemption never outlives
   * its reason: once a carrier row's Case names the primitive, its entry is deleted here.
   */
  private static final Map<String, String> CARRIERLESS_PRIMITIVES = carrierlessPrimitives();

  private static Map<String, String> carrierlessPrimitives() {
    final Map<String, String> entries = new TreeMap<>();
    entries.put("EXPR/log2",
        "ExprOp::LOG2 is read by no registered row; chroma_features, the row it was added for, is a scatter-add "
            + "by a computed bin index and waits on the computed-index store and keyed fold building blocks "
            + "(KernelSpecRowsAU.cpp)");
    return Collections.unmodifiableMap(entries);
  }

  /** {@code family/primitive} of every {@code PRIMITIVE_TRANSIENT_PROBE} line the native report carries. */
  private static TreeSet<String> declaredTransientProbeKeys() {
    final String report = Nd4j.getNativeOps().kernelSpecPrimitiveDeclarationReport();
    assertTrue(report != null && !report.isEmpty(), "kernelSpecPrimitiveDeclarationReport() returned nothing");
    final Pattern probe = Pattern.compile("^PRIMITIVE_TRANSIENT_PROBE (EXPR|TENSOR) (\\S+) \\S+ \\S+$");
    final TreeSet<String> keys = new TreeSet<>();
    for (String line : report.split("\n")) {
      final Matcher m = probe.matcher(line);
      if (m.matches()) keys.add(m.group(1) + "/" + m.group(2));
    }
    return keys;
  }

  /** Every ExprOp (KernelExpr.h) and every TensorOp (KernelTemplates.h) has a value row, against
   * the native enum-backed universe export rather than a duplicated Java name list; a primitive
   * no row carries is named in {@link #CARRIERLESS_PRIMITIVES} and held to its transient probe row. */
  @Test
  @Tag("fast")
  public void tableCoversThePrimitives() {
    TreeSet<String> named = new TreeSet<>();
    for (Case c : cases()) {
      String nativeSpelling = NATIVE_PRIMITIVE_SPELLING.getOrDefault(c.primitive, c.primitive);
      named.add(c.family + "/" + nativeSpelling);
    }
    Map<String, TreeSet<String>> universe = nativePrimitiveUniverse();
    final TreeSet<String> transientProbed = declaredTransientProbeKeys();
    List<String> missing = new ArrayList<>();
    List<String> staleExemptions = new ArrayList<>();
    for (String family : new String[] {"EXPR", "TENSOR"}) {
      for (String primitive : universe.get(family)) {
        final String key = family + "/" + primitive;
        final boolean carried = named.contains(key);
        final boolean exempt = CARRIERLESS_PRIMITIVES.containsKey(key);
        if (carried && exempt) {
          staleExemptions.add(key + " (a Case now carries it: delete its CARRIERLESS_PRIMITIVES entry)");
        } else if (!carried && !exempt) {
          missing.add(key);
        } else if (exempt && !transientProbed.contains(key)) {
          missing.add(key + " (exempt as carrierless, but the native report declares no transient probe row for it)");
        }
      }
    }
    for (String key : CARRIERLESS_PRIMITIVES.keySet()) {
      final String family = key.substring(0, key.indexOf('/'));
      final TreeSet<String> names = universe.get(family);
      if (names == null || !names.contains(key.substring(key.indexOf('/') + 1)))
        staleExemptions.add(key + " (not in the native universe: delete its CARRIERLESS_PRIMITIVES entry)");
    }
    assertTrue(missing.isEmpty(), "primitives with no value row: " + missing);
    assertTrue(staleExemptions.isEmpty(), "carrierless exemptions that no longer hold: " + staleExemptions);
  }

  /**
   * The native-defined special-function rows hold every lane to native, so native itself is held
   * here to independently known values (closed forms: ln sqrt(pi), the Euler-Mascheroni constant,
   * pi^2/6, zeta(3), erf/erfc and 1 - e^-x for the incomplete gamma at a = 1/2 and 1) within a few
   * units of the storage's precision -- a libm-grade special function is not correctly rounded.
   */
  @Test
  @Tag("fast")
  public void nativeSpecialFunctionsMatchKnownValues() {
    final double gamma = 0.5772156649015329;
    List<String> wrong = new ArrayList<>();
    for (DataType t : new DataType[] {DataType.FLOAT, DataType.DOUBLE}) {
      knownValues(wrong, "lgamma", t, new double[][] {{0.5, 1, 2, 3, 10, -0.5}},
          new double[] {0.5723649429247001, 0, 0, 0.6931471805599453, 12.801827480081469, 1.2655121234846454},
          (sd, x) -> sd.math().lgamma(x[0]));
      knownValues(wrong, "digamma", t, new double[][] {{1, 0.5, 2, 10}},
          new double[] {-gamma, -gamma - 2 * Math.log(2), 1 - gamma, 2.251752589066721},
          (sd, x) -> sd.math().digamma(x[0]));
      knownValues(wrong, "polygamma", t, new double[][] {{1, 1, 2}, {1, 0.5, 1}},
          new double[] {Math.PI * Math.PI / 6, Math.PI * Math.PI / 2, -2.4041138063191885},
          (sd, x) -> sd.math().polygamma(x[0], x[1]));
      knownValues(wrong, "igamma", t, new double[][] {{1, 1, 0.5}, {0.5, 2, 1}},
          new double[] {1 - Math.exp(-0.5), 1 - Math.exp(-2), 0.8427007929497149},
          (sd, x) -> byName(sd, "igamma", x[0].dataType(), x));
      knownValues(wrong, "igammac", t, new double[][] {{1, 0.5}, {2, 1}},
          new double[] {Math.exp(-2), 0.15729920705028513},
          (sd, x) -> byName(sd, "igammac", x[0].dataType(), x));
    }
    assertTrue(wrong.isEmpty(), "native special functions off their known values:\n  " + String.join("\n  ", wrong));
  }

  private static void knownValues(List<String> wrong, String op, DataType t, double[][] inputs, double[] known,
                                  BiFunction<SameDiff, SDVariable[], SDVariable> build) {
    DataType[] in = new DataType[inputs.length];
    Arrays.fill(in, t);
    Case c = new Case("KNOWN", op, op, t, in, shapes(inputs.length, known.length), inputs, t, null, build);
    double[] got = valuesOf(nativeOutput(c));
    // A few units of the storage's precision, relative, with the same absolute floor near zero.
    double tolerance = t == DataType.DOUBLE ? 1e-13 : 4e-7;
    for (int i = 0; i < known.length; i++) {
      double error = Math.abs(got[i] - known[i]);
      if (!(error <= tolerance * Math.max(1.0, Math.abs(known[i]))))
        wrong.add(op + "@" + t + " " + inputsAt(c, i) + ": known=" + known[i] + " native=" + got[i]
            + " |error|=" + error);
    }
  }

  // ── Execution ─────────────────────────────────────────────────────────────

  private static Map<String, INDArray> feeds(Case c) {
    Map<String, INDArray> f = new HashMap<>();
    for (int i = 0; i < c.inputs.length; i++) {
      INDArray v;
      if (c.exactInputs != null) v = Nd4j.createFromArray(c.exactInputs[i]).reshape(c.shapes[i]).castTo(c.inputTypes[i]);
      else if (c.shapes[i].length == 0) v = Nd4j.scalar(c.inputs[i][0]).castTo(c.inputTypes[i]);
      else if (c.inputs[i].length == 0) v = Nd4j.create(c.inputTypes[i], c.shapes[i]);
      else v = Nd4j.createFromArray(c.inputs[i]).reshape(c.shapes[i]).castTo(c.inputTypes[i]);
      f.put("in" + i, laidOut(v, c.layout));
    }
    return f;
  }

  /** `dense` (C order) holding the same logical values in `layout`. */
  private static INDArray laidOut(INDArray dense, Layout layout) {
    if (layout == Layout.C || dense.rank() == 0 || dense.isEmpty()) return dense;
    if (layout == Layout.F) return dense.dup('f');
    long[] shape = dense.shape();
    int last = shape.length - 1;
    long[] backingShape = shape.clone();
    INDArrayIndex[] window = new INDArrayIndex[shape.length];
    Arrays.fill(window, NDArrayIndex.all());
    if (layout == Layout.STEPPED) {
      backingShape[last] *= 2;
      window[last] = NDArrayIndex.interval(0, 2, backingShape[last]);
    } else {
      backingShape[0] += 3;
      window[0] = NDArrayIndex.interval(3, backingShape[0]);
    }
    INDArray view = Nd4j.zeros(dense.dataType(), backingShape).get(window);
    view.assign(dense);
    return view;
  }

  private static SDVariable[] placeholders(SameDiff sd, Case c) {
    SDVariable[] p = new SDVariable[c.inputs.length];
    for (int i = 0; i < p.length; i++) p[i] = sd.placeHolder("in" + i, c.inputTypes[i], c.shapes[i]);
    return p;
  }

  /**
   * The call the plan's slot of {@code c}'s op holds ({@link KernelSpecContract.RowCall}), from the graph {@link
   * #attemptRealAdmission} builds: each of the op's own operands in the op's order, typed and shaped as its placeholder
   * states it, the fed values of the row's declared literal operands (the plan keys a host-read placeholder's values,
   * so admission sees them), and the op's own arguments and output types. The census predicate is evaluated on exactly
   * this call ({@link LaneUnderTest#coverageOfCall}), never on the row's representative sample. An identity pad is
   * left out: it preserves each operand's type and shape, so the op's call is the same.
   */
  static KernelSpecContract.RowCall realCallOf(Case c) {
    KernelSpecContract row = KernelSpecContract.contract(c.row());
    assertNotNull(row, c.label("") + ": row " + c.row() + " has no KernelSpec contract");
    Set<Integer> literals = new TreeSet<>();
    for (KernelSpecContract.LiteralIntInput literal : row.getLiteralIntInputs()) literals.add(literal.getOperandIndex());
    try (SameDiff sd = SameDiff.create()) {
      SDVariable out = c.build.apply(sd, placeholders(sd, c));
      DifferentialFunction call = sd.getVariableOutputOp(out.name());
      SDVariable[] args = call.args();
      DataType[] types = new DataType[args.length];
      long[][] shapes = new long[args.length][];
      long[][] values = new long[args.length][];
      List<String> unresolvedOperands = new ArrayList<>();
      for (int i = 0; i < args.length; i++) {
        types[i] = args[i].dataType();
        shapes[i] = args[i].getShape();
        if (shapes[i] == null) unresolvedOperands.add(args[i].name());
      }
      if (!unresolvedOperands.isEmpty()) {
        Environment env = Nd4j.getEnvironment();
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        boolean previousHelpers = env.helpersAllowed();
        try {
          InferenceSession.setDynamicShapePlanEnabled(false);
          env.allowHelpers(false);
          Map<String, INDArray> resolved = sd.output(feeds(c), unresolvedOperands);
          for (int i = 0; i < args.length; i++) {
            if (shapes[i] == null) {
              INDArray arr = resolved.get(args[i].name());
              if (arr != null) shapes[i] = arr.shape();
            }
          }
          for (INDArray arr : resolved.values()) {
            if (arr != null) arr.close();
          }
        } finally {
          InferenceSession.setDynamicShapePlanEnabled(previousDsp);
          env.allowHelpers(previousHelpers);
        }
      }
      for (int i = 0; i < args.length; i++) {
        assertNotNull(shapes[i], c.label("") + ": operand " + i + " (" + args[i].name() + ") of " + call.opName()
            + " has no shape before execution, and the census cell of a call is decided from its operands");
        if (literals.contains(i)) {
          int fed = placeholderIndex(args[i].name());
          if (fed >= 0) {
            values[i] = new long[c.inputs[fed].length];
            for (int k = 0; k < values[i].length; k++) values[i][k] = (long) c.inputs[fed][k];
          } else {
            INDArray constant = args[i].getArr();
            assertNotNull(constant, c.label("") + ": literal operand " + i + " (" + args[i].name() + ") of "
                + call.opName() + " is neither a placeholder nor a constant");
            values[i] = constant.toLongVector();
          }
        } else if (args[i].getArr() != null && args[i].dataType().isIntType()) {
          values[i] = args[i].getArr().toLongVector();
        }
      }
      double[] tArgs;
      if (call instanceof CustomOp) {
        double[] rawT = ((CustomOp) call).tArgs();
        tArgs = rawT != null ? rawT : new double[0];
      } else if (call instanceof ScalarOp && ((ScalarOp) call).scalar() != null) {
        double scalar = ((ScalarOp) call).scalar().getDouble(0);
        Object[] extras = (call instanceof BaseOp && ((BaseOp) call).extraArgsAreConditionParams())
            ? ((BaseOp) call).extraArgs()
            : null;
        if (extras == null || extras.length == 0) {
          tArgs = new double[] {scalar};
        } else {
          tArgs = new double[extras.length + 1];
          tArgs[0] = scalar;
          for (int i = 0; i < extras.length; i++) {
            tArgs[i + 1] = extras[i] instanceof Number ? ((Number) extras[i]).doubleValue() : 0.0;
          }
        }
      } else if (call instanceof Op && ((Op) call).extraArgs() != null && ((Op) call).extraArgs().length > 0) {
        Object[] extras = ((Op) call).extraArgs();
        tArgs = new double[extras.length];
        for (int i = 0; i < extras.length; i++) {
          tArgs[i] = extras[i] instanceof Number ? ((Number) extras[i]).doubleValue() : 0.0;
        }
      } else {
        tArgs = new double[0];
      }
      long[] iArgs;
      if (call instanceof CustomOp) {
        long[] rawI = ((CustomOp) call).iArgs();
        iArgs = rawI != null ? rawI : new long[0];
      } else if (call instanceof BaseReduceOp && ((BaseReduceOp) call).dimensionsArr() != null) {
        iArgs = ((BaseReduceOp) call).dimensionsArr();
      } else if (call instanceof BaseIndexAccumulation && ((BaseIndexAccumulation) call).dimensionsArr() != null) {
        iArgs = ((BaseIndexAccumulation) call).dimensionsArr();
      } else {
        iArgs = new long[0];
      }
      SDVariable[] outs = call.outputVariables();
      DataType[] outputTypes = new DataType[outs.length];
      for (int k = 0; k < outs.length; k++) outputTypes[k] = outs[k].dataType();
      return new KernelSpecContract.RowCall(types, shapes, values, tArgs, iArgs, outputTypes);
    }
  }

  /** The case input a placeholder {@link #placeholders} named ("in&lt;k&gt;") feeds, or -1 for any other variable. */
  private static int placeholderIndex(String name) {
    if (name == null || !name.startsWith("in") || name.length() == 2) return -1;
    for (int i = 2; i < name.length(); i++) if (!Character.isDigit(name.charAt(i))) return -1;
    return Integer.parseInt(name.substring(2));
  }

  private static String buildOut(SameDiff sd, Case c, SDVariable[] operands) {
    SDVariable out = c.build.apply(sd, operands);
    String producer = sd.getVariableOutputOp(out.name()).opName();
    out.rename("out");
    sd.setOutputs("out");
    return producer;
  }

  /** The native kernel's output (DSP off, helpers off), from a freshly seeded generator. */
  private static INDArray nativeOutput(Case c) {
    Environment env = Nd4j.getEnvironment();
    boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
    boolean previousHelpers = env.helpersAllowed();
    try (SameDiff sd = SameDiff.create()) {
      InferenceSession.setDynamicShapePlanEnabled(false);
      env.allowHelpers(false);
      buildOut(sd, c, placeholders(sd, c));
      Nd4j.getRandom().setSeed(SEED);
      return sd.output(feeds(c), "out").get("out").dup();
    } finally {
      InferenceSession.setDynamicShapePlanEnabled(previousDsp);
      env.allowHelpers(previousHelpers);
    }
  }

  private static double[] valuesOf(INDArray a) {
    if (a.isEmpty()) return new double[0];
    return a.castTo(DataType.DOUBLE).dup('c').reshape(-1).toDoubleVector();
  }

  /**
   * The row's hand-written expectation, or native's own output for a native-defined row -- always
   * the dense C-order row's, so a view or F-order layout is held to the contiguous answer (native's
   * own layout handling included).
   */
  private static double[] expectedOf(Case c) {
    if (c.expected != null) return c.expected;
    Case reference = c.contiguous();
    return NATIVE_VALUES.computeIfAbsent(reference.cacheKey(NATIVE), k -> {
      if (PjrtCpuOracle.activeArtifactHasNoNativeKernels()) {
        // A descriptor artifact (TPU, Vulkan) has no libnd4j CPU kernels (every eager op and DSP slot runs the descriptor path), so
        // its own output is the lane, not native. The reference is the receipt an nd4j-native JVM wrote
        // (NativeReferenceReceipt), or the row skips with the reason: a lane is never compared with itself.
        NativeReferenceReceipt.Entry entry = NativeReferenceReceipt.require(k);
        NATIVE_TYPES.put(k, entry.dtype);
        if (entry.longs != null) NATIVE_LONGS.put(k, entry.longs);
        return entry.values;
      }
      INDArray out = nativeOutput(reference);
      NATIVE_TYPES.put(k, out.dataType());
      if (isInteger(out.dataType())) NATIVE_LONGS.put(k, longsOf(out));
      return valuesOf(out);
    });
  }

  private static boolean isInteger(DataType t) {
    return !t.isFPType() && t != DataType.BOOL;
  }

  /** Two's-complement bits of an integer array (a UINT64 above 2^63 keeps its bits). */
  private static long[] longsOf(INDArray a) {
    if (a.isEmpty()) return new long[0];
    return a.castTo(DataType.LONG).dup('c').reshape(-1).toLongVector();
  }

  /** The row's output dtype: declared, or native's own for a row that leaves it to native. */
  private static DataType outputTypeOf(Case c) {
    if (c.outputType != null) return c.outputType;
    expectedOf(c);
    return NATIVE_TYPES.get(c.contiguous().cacheKey(NATIVE));
  }

  private static void runNative(Case c) {
    assumeTrue(!PjrtCpuOracle.activeArtifactHasNoNativeKernels(),
        "a descriptor artifact (TPU, Vulkan) has no libnd4j CPU kernels: its eager path is its own lane"
            + " (DeclarableOp::executeOnDescriptorArtifact), so a 'native' run here would compare the lane with itself;"
            + " native values come from an nd4j-native JVM through NativeReferenceReceipt");
    double[] expected = expectedOf(c);
    INDArray first = nativeOutput(c);
    if (c.expected != null || c.layout != Layout.C) {
      assertValues(c.label(NATIVE), c, expected, first);
      return;
    }
    // Native-defined: native's output is the expectation every lane is held to, so it must reproduce.
    assertValues(c.label(NATIVE) + " [repeat]", c, valuesOf(first), nativeOutput(c));
  }

  /** The first of {@code c}'s {@link Case#memberRows} {@code lane} does not take for the call {@code c}
   *  makes ({@link #memberVerdict} is not CENTRAL_TYPED_ADMISSION: the native op runs it); null when the lane takes
   *  them all. */
  private static String memberNotTaken(LaneUnderTest lane, Case c, KernelSpecContract.LaneCallCoverage own) {
    for (String row : c.memberRows()) {
      if (!"CENTRAL_TYPED_ADMISSION".equals(memberVerdict(lane, c, own, row))) return row;
    }
    return null;
  }

  /** The first of {@code c}'s {@link Case#memberRows} whose census verdict for {@code lane}, for the call {@code c}
   *  makes ({@link #memberVerdict}), is DECLINE; null when none is. Such a case is pinned PREFERRED. */
  private static String memberDeclined(LaneUnderTest lane, Case c, KernelSpecContract.LaneCallCoverage own) {
    for (String row : c.memberRows()) {
      if ("DECLINE".equals(memberVerdict(lane, c, own, row))) return row;
    }
    return null;
  }

  /** The census on the call {@code c} makes of its own row, evaluated on that call itself ({@link
   *  LaneUnderTest#coverageOfCall} of {@link #realCallOf}, coordinator ruling 6c2725a5). The row's cell is the row's
   *  representative sample, which may be another call of the same (row, dtype): range's int-literal sample admits on
   *  OpenVINO while its DOUBLE-operand call has no exact op there. */
  private static KernelSpecContract.LaneCallCoverage ownCallCoverage(LaneUnderTest lane, Case c) {
    return lane.coverageOfCall(c.row(), realCallOf(c));
  }

  /** {@code lane}'s census verdict on {@code member}'s call in {@code c}: {@code own} ({@link #ownCallCoverage}) for the
   *  case's own row; for its producer row the cell {@link LaneUnderTest#callVerdict} reads. */
  private static String memberVerdict(LaneUnderTest lane, Case c, KernelSpecContract.LaneCallCoverage own, String member) {
    return member.equals(c.row()) ? own.getVerdict() : lane.callVerdict(member, c.dtype, callOutput(c, member));
  }

  /** The census cause and reason of the verdict {@link #memberVerdict} reads. */
  private static String memberCause(LaneUnderTest lane, Case c, KernelSpecContract.LaneCallCoverage own, String member) {
    if (!member.equals(c.row())) return lane.callCause(member, c.dtype, callOutput(c, member));
    return own.getReason().isEmpty() ? own.getCause() : own.getCause() + " " + own.getReason();
  }

  /** Why the native op runs {@code member}, a member the lane does not take: "verdict: cause". */
  private static String memberRouting(LaneUnderTest lane, Case c, KernelSpecContract.LaneCallCoverage own, String member) {
    return memberVerdict(lane, c, own, member) + ": " + memberCause(lane, c, own, member);
  }

  /** The output type {@code member}'s call writes in {@code c}, which names a keyed row's census cell
   *  ({@link LaneUnderTest#callVerdict}): the case's own output type for its row, none for its producer (a
   *  producer row is a contraction or arithmetic row, never keyed by an output-type argument). */
  private static DataType callOutput(Case c, String member) {
    return member.equals(c.row()) ? c.outputType : null;
  }

  /** Runs {@code c} on {@code lane} with every check below; returns the DSP diagnostics report its lane-executed call
   *  left (the one {@link #primitiveNotEmitted} reads), for a caller that reads more of it. */
  private static String runOnLane(LaneUnderTest lane, Case c) {
    String context = c.label(lane.coverageEngineName);
    lane.requireRunnable();
    // The census on the case's own call, never its row's sample cell (ownCallCoverage).
    KernelSpecContract.LaneCallCoverage own = ownCallCoverage(lane, c);
    // FORCED_MODE_AUDIT (RanInLaneStrategy's own javadoc) pins the DSP compiler to one exclusive,
    // non-AUTO GraphExecutionMode: no other backend, and no silent native fallback, may take the
    // segment (NativeDynamicShapePlan.cpp placeSegmentBackend's "strict mode" requiresCompilation
    // branch), so a row this lane's own central admission declines turns the compiling call below
    // into a hard "no backend admitted segment" failure instead of AUTO_MODE_TAGGED_AUDIT's graceful
    // per-segment decline (selectForPlan's setSegmentBackendOverride try/catch). The live coverage
    // census (KernelLaneCoverage.cpp) runs the exact same lane.admit(dispatch) central admission
    // real segment admission does -- coverageVerdict's own doc comment -- so checking it here before
    // attempting the call is that one shared predicate, not a second, hand-maintained exclusion list.
    if (lane.strategy == LaneUnderTest.RanInLaneStrategy.FORCED_MODE_AUDIT) {
      String declined = memberNotTaken(lane, c, own);
      if (declined != null) {
        assumeTrue(false, context + ": lane " + lane + " does not take '" + declined + "' per the live coverage"
            + " census, so the native op runs it: " + memberRouting(lane, c, own, declined));
      }
    }
    double[] expected = expectedOf(c);
    Environment env = Nd4j.getEnvironment();
    boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
    boolean previousHelpers = env.helpersAllowed();
    boolean previousFrozenConstantFolding = env.dspFrozenConstantFolding();
    Runnable restoreLane = lane.applyEnvironment();
    // Every member row admitted (CENTRAL_TYPED_ADMISSION): the lane must take the call, and every skip below is a
    // FAIL. A DECLINE member: the case is pinned PREFERRED (the lane, then native) on that row.
    String notTaken = memberNotTaken(lane, c, own);
    String declinedMember = memberDeclined(lane, c, own);
    LaneUnderTest.LanePin pin = null;
    // COMPILE carries the "<engine>: <op> emitted primitives" proof line primitiveNotEmitted reads
    // (RowDispatchTemplates.h logGenerated); SEGMENT carries the planner's reason for every segment
    // boundary and for a segment no lane is offered, which is what a stall (below) has to state. Both
    // are requested beside the lane's own proof categories. The scope EXTENDS the operator's
    // -Dnd4j.dsp.diagnostics mask and only RAISES the level, then restores both on close: an operator's
    // level=full keeps its stdout echo and the backend IR dumps (INC-c5fa1c56be30).
    try (SameDiff sd = SameDiff.create();
         DspDiagnostics.Scope diagnosticsScope = openDiagnosticsScope(lane)) {
      InferenceSession.setDynamicShapePlanEnabled(true);
      env.allowHelpers(false);
      // ADR-0141: disable frozen-constant folding for the duration of the case so 0-input pure ops
      // like tri are not sealed FROZEN_CONSTANT after warmup and skipped on subsequent calls before
      // the lane's compiled kernel executes.
      env.setDspFrozenConstantFolding(false);
      DspDiagnostics.clear();   // empties the ring only; mask and level are the scope's

      // A lane compiles values its segment produced, so each operand passes through an identity
      // the lane itself emits (x*1, b&b) wherever the lane emits that identity at the operand's type,
      // except an operand the row reads on the host (padOperands, hostReadInputs).
      SDVariable[] operands = padOperands(lane, c, placeholders(sd, c));
      String opName = buildOut(sd, c, operands);
      sd.setGraphExecutionMode(lane.mode);
      sd.setDspAutoCompileEnabled(true);
      sd.setDspNativeAutoCompileEnabled(true);
      // Pinned before the first, compiling call: no other backend's admission runs on, or decides, the case.
      // A declined own row was established DECLINE on its very call (own) above, so it takes the PREFERRED pin as is;
      // a producer row's DECLINE is its row cell's, which preferCallBeforeFirstCompile re-asserts.
      pin = declinedMember == null ? lane.pinBeforeFirstCompile(sd, context)
          : declinedMember.equals(c.row()) ? lane.preferredPin(sd, context)
          : lane.preferCallBeforeFirstCompile(sd, declinedMember, c.dtype, callOutput(c, declinedMember), context);

      Map<String, INDArray> feeds = feeds(c);
      Supplier<INDArray> call = () -> {
        Nd4j.getRandom().setSeed(SEED);
        return sd.output(feeds, "out").get("out").dup();
      };
      INDArray compiled;
      try {
        compiled = call.get();
      } catch (RuntimeException refused) {
        // A FORCED_MODE_AUDIT mode, like an EXCLUSIVE pin, offers a segment to its one lane only, so a slot
        // that lane does not take fails the plan with the lane's own reason. A case whose every member row the
        // lane admits is a decline on an admitted cell: a defect, never routing (ADR-0167). Otherwise the lane
        // did not take the call, as a declined pin is below.
        RuntimeException attributed = pin.attributed(refused, null, context);
        String message = String.valueOf(refused.getMessage());
        boolean laneRefused = message.contains("no backend admitted segment");
        if (laneRefused && notTaken == null)
          fail(context + ": lane " + lane + " refused a call whose every member row it admits: " + message, refused);
        assumeTrue(!laneRefused, context + ": lane " + lane + " did not take the call: " + message);
        throw attributed;
      }
      assertValues(context + " [compiling call]", lane, c, expected, compiled);
      DspHandle handle = sd.dsp();
      DspPlanCompilation.requireCompiled(handle, context);
      List<String> declines = lane.selectForPlan(handle, context);
      assertValues(context + " [after lane selection]", lane, c, expected, call.get());
      if (!declines.isEmpty()) {
        // A decline of a case whose every member row the lane admits is a defect. Otherwise the native op
        // runs the member the lane does not take, and its values were held above ([compiling call], [after
        // lane selection]). A zero-element output never reaches a lane (it is skipped centrally).
        if (notTaken == null)
          fail(context + ": lane " + lane + " declined a segment of a call whose every member row it admits: " + declines);
        assumeTrue(false, context + ": lane " + lane + " did not take the segment, so the native op runs it: "
            + (declinedMember == null || declinedMember.equals(c.row())
                ? memberRouting(lane, c, own, notTaken) + " " + declines
                : lane.declineCallRoutingCause(declinedMember, c.dtype, callOutput(c, declinedMember), declines,
                    context)));
      }

      if (lane.strategy != LaneUnderTest.RanInLaneStrategy.DIAGNOSTICS_BACKEND_EVENT) {
        String notEmitted = laneDidNotEmit(lane, handle, opName);
        if (notEmitted != null) {
          String unadmitted = plannerUnadmitted(DspDiagnostics.getJsonReport(), opName);
          String why = context + ": " + notEmitted + (unadmitted == null ? "" : " (planner: " + unadmitted + ")");
          if (notTaken == null) fail(why + ", though the lane admits every member row");
          assumeTrue(false, why);
        }
      }
      INDArray inLane;
      try {
        inLane = DspPlanCompilation.executeUntilLaneExecuted(handle, call, context);
      } catch (AssertionFailedError stalled) {
        // A stall names the segment only. The planner leaves a slot the lane declines at the
        // presented shapes in a segment of its own that no lane compiles, and says why (SEGMENT):
        // that member did not run in the lane, the same unverified outcome laneDidNotEmit gives a
        // one-member row. A stall the planner gives no reason for fails, with the whole ring.
        String report = DspDiagnostics.getJsonReport();
        for (String member : c.memberRows()) {
          String unadmitted = plannerUnadmitted(report, member);
          if (unadmitted != null && "CENTRAL_TYPED_ADMISSION".equals(memberVerdict(lane, c, own, member)))
            fail(context + ": lane " + lane + " did not take '" + member + "', a row it admits: " + unadmitted);
          assumeTrue(unadmitted == null, context + ": lane " + lane + " did not take '" + member + "': " + unadmitted);
        }
        throw new AssertionFailedError(stalled.getMessage() + "\nDSP diagnostics: " + report, stalled);
      }
      assertValues(context + " [lane-executed call]", lane, c, expected, inLane);
      String diagnostics = DspDiagnostics.getJsonReport();
      // Replay with different values at the same shapes, then the originals again: a lane that froze
      // an operand's values (a baked constant, stale staging) keeps answering the previous call.
      Case reversed = c.reversed();
      if (reversed != null) {
        double[] expectedReversed = expectedOf(reversed);
        Map<String, INDArray> reversedFeeds = feeds(reversed);
        for (int round = 0; round < 2; round++) {
          Nd4j.getRandom().setSeed(SEED);
          assertValues(context + " [replay, reversed values, round " + round + "]", lane, reversed, expectedReversed,
              sd.output(reversedFeeds, "out").get("out").dup());
          assertValues(context + " [replay, original values, round " + round + "]", lane, c, expected, call.get());
        }
      }
      lane.assertEmittedInLane(handle, opName, diagnostics, context);
      // The row is named for a primitive: matching values prove the op, not that the lane's kernel
      // reached that primitive. A row whose kernel never did is unverified for it, not a pass.
      String unexercised = primitiveNotEmitted(lane, opName, c, diagnostics);
      assumeTrue(unexercised == null, context + ": " + unexercised);
      return diagnostics;
    } finally {
      if (pin != null) pin.close();
      restoreLane.run();
      InferenceSession.setDynamicShapePlanEnabled(previousDsp);
      env.setDspFrozenConstantFolding(previousFrozenConstantFolding);
      env.allowHelpers(previousHelpers);
    }
  }

  /**
   * The lane's proof categories plus COMPILE and SEGMENT, added to whatever mask is live, at no less
   * than DETAILED and never below the level already set. Closing the scope restores both.
   */
  private static DspDiagnostics.Scope openDiagnosticsScope(LaneUnderTest lane) {
    int previousLevel = Nd4j.getNativeOps().dspDiagGetLevel();
    DspDiagnostics.Scope scope = DspDiagnostics.scope(
        lane.proofDiagnosticCategories() | DspDiagnostics.COMPILE | DspDiagnostics.SEGMENT);
    DspDiagnostics.setLevel(Math.max(previousLevel, DspDiagnostics.LEVEL_DETAILED));
    return scope;
  }

  /**
   * Every case {@link #cases()} declares, for {@link KernelLaneCoverageRuntimeInvariantTest}'s
   * census-vs-real-admission check: the SAME table {@link #primitiveValueCases} parameterizes
   * {@link #primitiveValue} from, never a second, parallel case table.
   */
  static List<Case> casesForCoverageInvariant() {
    return cases();
  }

  /**
   * Builds {@code c}'s graph bound to {@code lane}'s own forced compiled mode -- the identical
   * placeholders/{@link #identityPad}/{@link #buildOut}/{@link #feeds} construction {@link
   * #runOnLane} uses, minus its value and diagnostics assertions -- and attempts to admit it,
   * exactly as {@link #runOnLane} does with its own compiling call plus {@link
   * LaneUnderTest#selectForPlan}. The graph is pinned EXCLUSIVE to the lane before that call
   * ({@link LaneUnderTest#pinBeforeFirstCompile}) whatever the census says, so the admission measured
   * here is never gated on the census it is compared with. Returns {@code null} when the lane admitted the op: it compiled
   * and selected the plan with no decline, and the case's own op slot sits in a segment the lane
   * owns, either compiled by it or run inside it as the lane's native region (an ADR-0141 SUPPLY).
   * Otherwise it returns the decline reason: the hard compile-time "no backend admitted segment"
   * failure a {@code FORCED_MODE_AUDIT} lane throws, the pinned rule's fail-closed rejection
   * (ADR-0167) an {@code AUTO_MODE_TAGGED_AUDIT} lane throws, the graceful per-segment declines
   * {@link LaneUnderTest#selectForPlan} collects for every other strategy, or {@link #laneDidNotTake}'s
   * reason when the plan admitted other slots but left this op out of every lane segment. A plan that
   * compiles proves nothing about the op by itself: the planner leaves a slot the lane declines as a
   * gap outside the lane's segments (MLX: "slot 1 op 'log1p' unadmitted", the segment shrinks to
   * the identity pad), and the plan still compiles. Never a second, parallel admission predicate:
   * every outcome comes from the exact same {@code sd.output()}/{@code selectForPlan} calls and
   * segment compilation audit real production compilation makes, the audit {@link #runOnLane}
   * reads through {@link #laneDidNotEmit}.
   */
  static String attemptRealAdmission(LaneUnderTest lane, Case c) {
    Environment env = Nd4j.getEnvironment();
    boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
    boolean previousHelpers = env.helpersAllowed();
    boolean previousFrozenConstantFolding = env.dspFrozenConstantFolding();
    Runnable restoreLane = lane.applyEnvironment();
    LaneUnderTest.LanePin pin = null;
    try (SameDiff sd = SameDiff.create()) {
      InferenceSession.setDynamicShapePlanEnabled(true);
      env.allowHelpers(false);
      env.setDspFrozenConstantFolding(false);
      String opName = buildOut(sd, c, padOperands(lane, c, placeholders(sd, c)));
      sd.setGraphExecutionMode(lane.mode);
      sd.setDspAutoCompileEnabled(true);
      sd.setDspNativeAutoCompileEnabled(true);
      pin = lane.pinBeforeFirstCompile(sd, "coverage-runtime-invariant");
      Map<String, INDArray> feeds = feeds(c);
      try {
        Nd4j.getRandom().setSeed(SEED);
        sd.output(feeds, "out").get("out");
      } catch (RuntimeException compileFailure) {
        // Only the cascade's own admission refusal is a decline. Any other failure (a kernel
        // crash, a shape or dtype error) is a defect and must surface, never read as a decline.
        for (Throwable t = compileFailure; t != null; t = t.getCause()) {
          String message = String.valueOf(t.getMessage());
          if (message.contains("graph backend cascade: no backend admitted segment")) return "compile: " + message;
          // rejectUnloweredExecution (NativeDynamicShapePlan.cpp): a plan that requires complete lowering fails closed
          // when no backend admitted a segment. Only that reason is a decline. Any other outcome (a lowering that
          // threw, a capture failure) is a defect and rethrows below.
          if (message.contains("complete graph lowering required but segment")
              && message.contains("reason=no_backend_admitted_segment"))
            return "compile: " + message;
          // The ADR-0167 fail-closed pin: either the pinned backend rejected the concrete lowering, or no backend the
          // rule lists can realize the slot (RoutingPolicySegmentHelpers.cpp).
          if (message.contains("nd4j.dsp.opBackendPriority rule '")
              && (message.contains("' rejected the concrete lowering")
                  || message.contains("but no listed backend can realize it")))
            return "compile: " + message;
        }
        throw compileFailure;
      }
      DspHandle handle = sd.dsp();
      DspPlanCompilation.requireCompiled(handle, "coverage-runtime-invariant");
      List<String> declines = lane.selectForPlan(handle, "coverage-runtime-invariant");
      if (!declines.isEmpty()) return "segment declines " + declines;
      // The call after selection compiles the segments pinned to the lane, so the audit names the
      // backend that owns each slot (runOnLane reads laneDidNotEmit after the same call).
      Nd4j.getRandom().setSeed(SEED);
      sd.output(feeds, "out").get("out");
      return laneDidNotTake(lane, handle, opName);
    } finally {
      if (pin != null) pin.close();
      restoreLane.run();
      InferenceSession.setDynamicShapePlanEnabled(previousDsp);
      env.setDspFrozenConstantFolding(previousFrozenConstantFolding);
      env.allowHelpers(previousHelpers);
    }
  }

  /**
   * The operands {@link #runOnLane} and {@link #attemptRealAdmission} hand the case's graph: every
   * placeholder passed through {@link #identityPad}, except the positions {@link #hostReadInputs}
   * names, which stay the bare placeholder. The ONE construction both share, so the admission the
   * census is compared with is attempted on the graph the value test runs.
   */
  private static boolean hasZeroExtent(long[] shape) {
    if (shape == null) return false;
    for (long extent : shape) {
      if (extent == 0) return true;
    }
    return false;
  }

  private static SDVariable[] padOperands(LaneUnderTest lane, Case c, SDVariable[] raw) {
    List<Integer> hostRead = hostReadInputs(c);
    SDVariable[] operands = new SDVariable[raw.length];
    for (int i = 0; i < raw.length; i++) {
      boolean skipPad = hostRead.contains(i) || hasZeroExtent(c.shapes[i]);
      operands[i] = skipPad ? raw[i] : identityPad(lane, raw[i], c.inputTypes[i]);
    }
    return operands;
  }

  /**
   * The input positions of {@code c}'s row that real admission requires to be external (host-readable
   * before the plan runs) rather than produced by an op inside the plan. A placeholder is such an
   * input; {@link #identityPad} turns it into an in-plan product, which the native admission declines
   * for these positions only. Each entry is read from the native admission code, not inferred; a
   * position that cannot be proven is not listed and stays padded.
   *
   * <ul>
   *   <li>{@code range} (the ARITHMETIC_SEQUENCE row): input 0 whenever the op has any tensor input,
   *       and input 2 when it has three (ArithmeticSequenceContract.cpp:84-91,
   *       arithmeticSequenceRowAdmissionReason). Each must be a graph constant, a frozen-constant
   *       slot's output or an external shape control (constantSourceAdmissionReason,
   *       ArithmeticSequenceContract.cpp:43-62); a placeholder is the last, because range declares
   *       setShapeValueInputs({0, 1, 2}) (range.cpp:343) and isExternalShapeControlInput
   *       (DspAnalysisUtils.h:397-408) holds for a placeholder at a declared position, while a padded
   *       operand is the "is not a frozen-constant slot's output" decline. Input 1 (limit) is never
   *       resolved at admission or build (ArithmeticSequenceContract.cpp:76-83); the shape-value
   *       pre-pass drains an in-plan producer of a declared shape-value input (RowDispatchDescribe.cpp:
   *       436-439), so it keeps its pad.</li>
   *   <li>{@code gather} (INDIRECT GATHER row, indexOperand 1, dataOperand 0,
   *       KernelSpecOpTable.cpp:3493-3497): the index operand, input 1. The row's checkIndices guard
   *       (default on for plain gather, IndexMovement.cpp:199-203) classifies an op-produced index
   *       operand DEVICE_PRODUCED (IndexMovement.cpp:271-282), which every lane declines
   *       (inPlanCheckOperandRejection, RowDispatchDescribe.cpp:390-394, ADR-0145 case (iii)); a
   *       placeholder is EXTERNAL_INPUT and admitted (IndexMovement.cpp:276-277). The data operand
   *       (input 0) is not read by the guard on the host and keeps its pad. The 2-input form is the
   *       only one the table builds; a third (axis tensor) input is a host control at position 2
   *       (indexReadAxisInput, IndexReadSlot.h:19-22, IndexMovement.cpp:219-220, 283-289) whose
   *       declaration this table does not exercise, so a gather case with any other input count fails
   *       here instead of being padded without proof.</li>
   * </ul>
   *
   * <p>Not listed, with the reason: {@code affine_grid}'s size operand (input 1) is a declared
   * shape-value input (affine_grid.cpp:97), but an in-plan producer of one is drained and keyed by the
   * shape pre-pass and is no admission decline (RowDispatchDescribe.cpp:436-439); every reduction,
   * scan and slice row in the table carries its axes/bounds as iArgs, not as input operands.
   */
  private static List<Integer> hostReadInputs(Case c) {
    int n = c.inputTypes.length;
    switch (c.row()) {
      case "range": {
        List<Integer> inputs = new ArrayList<>();
        if (n > 0) inputs.add(0);
        if (n == 3) inputs.add(2);
        return inputs;
      }
      case "gather":
        if (n != 2) throw new IllegalStateException(c.label("") + ": gather case has " + n
            + " inputs; only the (data, indices) form's host-read positions are proven in hostReadInputs");
        return Collections.singletonList(1);
      default:
        return Collections.emptyList();
    }
  }

  private static SDVariable identityPad(LaneUnderTest lane, SDVariable v, DataType type) {
    if (type == DataType.BOOL) {
      return lane.takes("boolean_and", type) ? v.getSameDiff().math().and(v, v) : v;
    }
    return lane.takes("multiply", type) ? v.mul(1.0) : v;
  }

  /**
   * Null when a segment this lane owns compiled {@code opName} into its own body; otherwise the
   * lane's own audit entry for the op (or the fact that no segment carries it).
   */
  /**
   * Null when the lane's kernel for {@code opName} reached the case's primitive -- read from the
   * central proof line {@code "<engine>: <op> emitted primitives expr=[..] tensor=[..]"}
   * (RowDispatchTemplates.h logGenerated / logGeneratedFromCache), either as the lane's own
   * statement or through a shared composition/expansion ({@code ~expanded}) -- otherwise why not.
   */
  private static String primitiveNotEmitted(LaneUnderTest lane, String opName, Case c, String diagnostics) {
    // Only EXPR/TENSOR rows are named for one primitive; every other family names a scenario
    // (size, layout, shape, dtype mix, conversion pair, replay, fusion) whose claim is its values.
    if (!c.family.equals("EXPR") && !c.family.equals("TENSOR")) return null;
    Pattern line = Pattern.compile("(?<![\\w])" + Pattern.quote(lane.coverageEngineName) + ": "
        + Pattern.quote(opName) + " emitted primitives expr=\\[([^\\]]*)\\] tensor=\\[([^\\]]*)\\]",
        Pattern.CASE_INSENSITIVE);
    Matcher m = line.matcher(diagnostics == null ? "" : diagnostics);
    boolean expr = c.family.equals("EXPR");
    String wanted = expr ? nativePrimitiveName(c.primitive) : c.primitive;
    List<String> reached = new ArrayList<>();
    while (m.find()) {
      for (String entry : (expr ? m.group(1) : m.group(2)).split(",")) {
        if (entry.isEmpty()) continue;
        String name = entry.replaceFirst("~.*$", "");
        if (name.equals(wanted)) return null;
        reached.add(entry);
      }
    }
    if (reached.isEmpty() && !m.reset().find())
      return "UNWITNESSED: lane " + lane + " published no emitted-primitives line for " + opName;
    return "UNEXERCISED: lane " + lane + "'s kernel for " + opName + " never reached " + c.family + "/"
        + c.primitive + " (reached " + reached + ")";
  }

  /** KernelExpr.cpp's exprOpName spelling of a value row's ExprOp name: comparisons drop "cmp_". */
  private static String nativePrimitiveName(String primitive) {
    return primitive.startsWith("cmp_") ? primitive.substring("cmp_".length()) : primitive;
  }

  // ── INC-831c17766a23: the node-count curve of the whole-space row statistics ──

  /** The class extents the node-count curve is read at, memory-capped at 2^14 (INC-831c17766a23). */
  private static final int[] NODE_COUNT_EXTENTS = {1 << 10, 1 << 12, 1 << 14};

  /** Set to {@code true} to run {@link #distillationKlLossRssProxy}, alone, under a memory cap. */
  private static final String RSS_PROXY_PROPERTY = "kernel.primitive.rssProxy";

  /** The GATHER_ROW row's distillation_kl_loss call over [4, classes]: every label a valid class, one the last. */
  private static Case distillationAtExtent(int classes) {
    DataType t = DataType.FLOAT;
    double[] labels = {2, classes - 1, 0, classes / 2 + 1};
    return new Case("TENSOR", "GATHER_ROW", "distillation_kl_loss", t, new DataType[] {t, t, DataType.LONG},
        new long[][] {{4, classes}, {4, classes}, {4}},
        new double[][] {ramp(4 * classes, 14), ramp(4 * classes, 15), labels}, t, null,
        (sd, x) -> new DistillationKLLoss(sd, x[0], x[1], x[2], 4.0, 0.5).outputVariable());
  }

  /**
   * Every {@code "<engine>: <op> EMITTED_COUNTS expr=[name:n,...] tensor=[NAME:n,...]"} line (RowDispatchTemplates.h
   * logGenerated / logGeneratedFromCache) the report holds for {@code opName}, in order: each map one line's counts,
   * keyed {@code expr/<name>} for an ExprOp and {@code tensor/<NAME>} for a TensorOp.
   */
  private static List<Map<String, Long>> emittedCounts(LaneUnderTest lane, String opName, String diagnostics) {
    Pattern line = Pattern.compile("(?<![\\w])" + Pattern.quote(lane.coverageEngineName) + ": "
        + Pattern.quote(opName) + " EMITTED_COUNTS expr=\\[([^\\]]*)\\] tensor=\\[([^\\]]*)\\]",
        Pattern.CASE_INSENSITIVE);
    Matcher m = line.matcher(diagnostics == null ? "" : diagnostics);
    List<Map<String, Long>> out = new ArrayList<>();
    while (m.find()) {
      Map<String, Long> counts = new LinkedHashMap<>();
      putEmittedCounts(counts, "expr/", m.group(1));
      putEmittedCounts(counts, "tensor/", m.group(2));
      out.add(counts);
    }
    return out;
  }

  /** Each {@code NAME:n} of one EMITTED_COUNTS list, keyed {@code family + NAME}. */
  private static void putEmittedCounts(Map<String, Long> counts, String family, String list) {
    for (String entry : list.split(",")) {
      if (entry.isEmpty()) continue;
      int colon = entry.lastIndexOf(':');
      counts.put(family + entry.substring(0, colon), Long.valueOf(entry.substring(colon + 1)));
    }
  }

  /** The sum of {@code counts}' entries of one family ({@code "expr/"} or {@code "tensor/"}). */
  private static long emittedTotal(Map<String, Long> counts, String family) {
    long total = 0;
    for (Map.Entry<String, Long> entry : counts.entrySet())
      if (entry.getKey().startsWith(family)) total += entry.getValue();
    return total;
  }

  /** The entries of one family, with the family prefix dropped, in the line's order. */
  private static Map<String, Long> emittedFamily(Map<String, Long> counts, String family) {
    Map<String, Long> out = new LinkedHashMap<>();
    for (Map.Entry<String, Long> entry : counts.entrySet())
      if (entry.getKey().startsWith(family)) out.put(entry.getKey().substring(family.length()), entry.getValue());
    return out;
  }

  /** Every {@code "<engine>: <op> emitted primitives expr=[..] tensor=[..]"} proof line's record for {@code opName},
   *  fresh or {@code (cached)}, in order: the {@code expr=[..] tensor=[..]} text {@link #primitiveNotEmitted} reads. */
  private static List<String> emittedPrimitivesLines(LaneUnderTest lane, String opName, String diagnostics) {
    Pattern line = Pattern.compile("(?<![\\w])" + Pattern.quote(lane.coverageEngineName) + ": "
        + Pattern.quote(opName) + " emitted primitives (expr=\\[[^\\]]*\\] tensor=\\[[^\\]]*\\])",
        Pattern.CASE_INSENSITIVE);
    Matcher m = line.matcher(diagnostics == null ? "" : diagnostics);
    List<String> out = new ArrayList<>();
    while (m.find()) out.add(m.group(1));
    return out;
  }

  /** CoreConfig::defaultKernelSpecProbeCacheCapacity: the probe verdict cache's default capacity. */
  private static final int PROBE_CACHE_DEFAULT_CAPACITY = 8192;

  /** fused_layer_norm_bp's dLdg over [rows, 40] (gain, gradOut and bias beside it): a parameter gradient its row
   *  kernel folds in layerNormParamChunks(rows) chunks (nativeNormParamOrder), a stage of the dispatch of its own. */
  private static Case fusedLayerNormBpAtRows(int rows) {
    DataType t = DataType.FLOAT;
    int width = 40;
    return new Case("SIZE", "NORM.paramChunks.rows" + rows, "fused_layer_norm_bp", t, new DataType[] {t, t, t, t},
        new long[][] {{rows, width}, {width}, {rows, width}, {width}},
        new double[][] {ramp(rows * width, 41), ramp(width, 42), ramp(rows * width, 43), ramp(width, 44)}, t, null,
        (sd, x) -> new FusedLayerNormBp(sd, x[0], x[1], x[2], x[3], 1e-5).outputVariables()[1]);
  }

  /**
   * A probe-cache miss between two stages of one dispatch leaves the real emission's record intact
   * (EmissionProbe.h's EmittedPrimitivesSuspendScope). Every stage re-admits its dispatch, and on a cache miss
   * admission re-runs the lane's whole dry-run emission. That run's first stage clears the emitting thread's record,
   * so without the suspend the real emission loses its earlier stages' bits and counts and gains the probe's.
   * Capacity 0 (nd4j.kernelspec.probeCacheCapacity) forces that miss at every stage; the default capacity misses only
   * at the first admission. Every line either run publishes for the dispatch -- each probe's, the real emission's, a
   * cached reuse of it -- carries the same record.
   * The lane is OPENVINO, a lane that still declares probeEmission: CPU-MLIR's probe is retired (ADR-0202 CWU-4.2),
   * so a miss there dry-runs nothing. This witness retires with EmissionProbe.h, after the last probing lane retires.
   */
  @Test
  public void probeCacheMissBetweenStagesKeepsTheEmissionRecord() {
    LaneUnderTest lane = LaneUnderTest.OPENVINO;
    Case c = fusedLayerNormBpAtRows(130);
    Environment env = Nd4j.getEnvironment();
    int previous = env.kernelSpecProbeCacheCapacity();
    List<String> primitives = new ArrayList<>();
    List<Map<String, Long>> counts = new ArrayList<>();
    try {
      for (int capacity : new int[] {0, PROBE_CACHE_DEFAULT_CAPACITY}) {
        env.setKernelSpecProbeCacheCapacity(capacity);
        String context = c.label(lane.coverageEngineName) + " at probe cache capacity " + capacity;
        String diagnostics = runOnLane(lane, c);
        List<String> proof = emittedPrimitivesLines(lane, c.op, diagnostics);
        List<Map<String, Long>> applied = emittedCounts(lane, c.op, diagnostics);
        assertFalse(proof.isEmpty(), context + ": no emitted primitives line for " + c.op);
        assertFalse(applied.isEmpty(), context + ": no EMITTED_COUNTS line for " + c.op);
        System.out.println("probe-miss regression " + context + ": emitted primitives " + proof
            + ", EMITTED_COUNTS " + applied);
        primitives.addAll(proof);
        counts.addAll(applied);
      }
    } finally {
      env.setKernelSpecProbeCacheCapacity(previous);
    }
    for (String other : primitives)
      assertEquals(primitives.get(0), other, "an emitted primitives record of one dispatch differs: " + primitives);
    for (Map<String, Long> other : counts)
      assertEquals(counts.get(0), other, "an EMITTED_COUNTS record of one dispatch differs: " + counts);
  }

  /** Whether the report holds a typed {@code "<engine>: <op> emitted primitives UNWITNESSED stage k ..."} line. */
  private static boolean unwitnessedLine(LaneUnderTest lane, String opName, String diagnostics) {
    return Pattern.compile("(?<![\\w])" + Pattern.quote(lane.coverageEngineName) + ": " + Pattern.quote(opName)
        + " emitted primitives UNWITNESSED stage ", Pattern.CASE_INSENSITIVE)
        .matcher(diagnostics == null ? "" : diagnostics).find();
  }

  /**
   * CPU_MLIR control for the slot-keyed witness (EmissionEvidence.h's rememberEmittedStage): the lane emits every stage
   * of a dispatch it compiles, so its witness is always the full union of the stage slots -- never an UNWITNESSED line
   * -- and forgetting the slot store (forgetEmittedWitnesses) between two runs changes nothing either publishes. The
   * Vulkan pipeline hook has no cache to retire on this backend and must say so rather than answer 0.
   * Run with {@code -Dbackend.artifactId=nd4j-native}.
   */
  @Test
  public void slotKeyedWitnessIsCompleteOnAnAllStageLane() {
    LaneUnderTest lane = LaneUnderTest.CPU_MLIR;
    Case c = fusedLayerNormBpAtRows(130);
    String context = c.label(lane.coverageEngineName);
    String first = runOnLane(lane, c);
    List<String> proof = emittedPrimitivesLines(lane, c.op, first);
    List<Map<String, Long>> counts = emittedCounts(lane, c.op, first);
    assertFalse(proof.isEmpty(), context + ": no emitted primitives line for " + c.op);
    assertFalse(counts.isEmpty(), context + ": no EMITTED_COUNTS line for " + c.op);
    assertFalse(unwitnessedLine(lane, c.op, first), context + ": an all-stage lane published UNWITNESSED");
    for (String other : proof) assertEquals(proof.get(0), other, context + ": witness lines differ: " + proof);
    for (Map<String, Long> other : counts) assertEquals(counts.get(0), other, context + ": EMITTED_COUNTS differ: " + counts);

    Nd4j.getNativeOps().forgetEmittedWitnesses();
    String second = runOnLane(lane, c);
    assertFalse(unwitnessedLine(lane, c.op, second), context + ": UNWITNESSED after forgetEmittedWitnesses");
    for (String report : new String[] {first, second})
      assertFalse(report.contains("UNWITNESSED (no lane name)"),
          context + ": an emission path published its witness under no lane name");
    for (String other : emittedPrimitivesLines(lane, c.op, second))
      assertEquals(proof.get(0), other, context + ": the witness changed after forgetEmittedWitnesses");
    for (Map<String, Long> other : emittedCounts(lane, c.op, second))
      assertEquals(counts.get(0), other, context + ": EMITTED_COUNTS changed after forgetEmittedWitnesses");
    System.out.println("slot witness control " + context + ": emitted primitives " + proof.get(0)
        + ", EMITTED_COUNTS " + counts.get(0));

    RuntimeException thrown = assertThrows(RuntimeException.class,
        () -> Nd4j.getNativeOps().invalidateVulkanPipelinesNamed("rowdispatch:"),
        "invalidateVulkanPipelinesNamed must throw on a backend without a Vulkan pipeline cache");
    assertTrue(thrown.getMessage() != null && thrown.getMessage().contains("no Vulkan pipeline cache"),
        "the throw names the missing cache: " + thrown.getMessage());
  }

  // ── INC-18b184531d33: the norm-param gradient fold's node count, measured before any fix is sized ──

  /** Set to {@code true} to run {@link #normParamGradientNodeCount}, one point at a time, under a memory cap. */
  private static final String INC_18B_PROPERTY = "kernel.primitive.inc18bMeasure";

  /** The incident's row counts: layerNormParamChunks (ceil(rows / 64)) = 3, 64 and 1024 chunks. */
  private static final int[] NORM_PARAM_ROWS = {130, 4096, 65536};

  /** layer_norm_bp's dLdg over [rows, 40] (gain, bias, gradOut beside it): the composite row whose gradients take
   *  the generic reduce order (nativeNormParamOrder), the control beside fused_layer_norm_bp's chunked one. */
  private static Case layerNormBpAtRows(int rows) {
    DataType t = DataType.FLOAT;
    int width = 40;
    return new Case("SIZE", "NORM.paramControl.rows" + rows, "layer_norm_bp", t, new DataType[] {t, t, t, t},
        new long[][] {{rows, width}, {width}, {width}, {rows, width}},
        new double[][] {ramp(rows * width, 45), ramp(width, 46), ramp(width, 47), ramp(rows * width, 48)}, t, null,
        (sd, x) -> new LayerNormBp(sd, x[0], x[1], x[2], x[3], false, 1).outputVariables()[1]);
  }

  /** ceil(rows / 64): kernelspec::layerNormParamChunks (ReduceBlock.cpp), the chunk count a fused row folds in. */
  private static long layerNormParamChunks(long rows) {
    return rows <= 0 ? 0 : (rows + 63) / 64;
  }

  static Stream<Object[]> normParamGradientNodeCountPoints() {
    List<Object[]> out = new ArrayList<>();
    for (int rows : NORM_PARAM_ROWS) {
      out.add(new Object[] {"fused_layer_norm_bp/rows" + rows,
          (Runnable) () -> measureNormParamNodeCount(fusedLayerNormBpAtRows(rows), rows)});
      out.add(new Object[] {"layer_norm_bp/rows" + rows,
          (Runnable) () -> measureNormParamNodeCount(layerNormBpAtRows(rows), rows)});
    }
    return out.stream();
  }

  /** One INC-18b184531d33 point on OpenVINO, which folds a chunked pass in-program (kFoldsChunksInProgram). */
  private static void measureNormParamNodeCount(Case c, int rows) {
    LaneUnderTest lane = LaneUnderTest.OPENVINO;
    String context = c.label(lane.coverageEngineName) + " at " + rows + " rows";
    Map<String, Long> counts = countsOnLane(lane, c, context);
    System.out.println("INC-18b184531d33 " + context + " rows=" + rows + " paramChunks=" + layerNormParamChunks(rows)
        + " ExprOp applications=" + emittedTotal(counts, "expr/")
        + " TensorOp applications=" + emittedTotal(counts, "tensor/")
        + " expr=" + emittedFamily(counts, "expr/") + " tensor=" + emittedFamily(counts, "tensor/"));
  }

  /**
   * INC-18b184531d33's first measurement. No bound is asserted, because the incident sizes its fix from this number:
   * the TensorOp applications one norm parameter-gradient dispatch emits on an in-program-chunk lane at 130, 4096 and
   * 65536 rows, fused_layer_norm_bp (layerNormParamChunks chunks) beside the layer_norm_bp control. Each point runs
   * every {@link #runOnLane} check, values bit-equal to native included. Run one point at a time, alone, memory-capped:
   * {@code -Dtest=KernelPrimitiveValueTest#normParamGradientNodeCount* -Dkernel.primitive.inc18bMeasure=true}.
   */
  @ParameterizedTest(name = "{0}")
  @MethodSource("normParamGradientNodeCountPoints")
  public void normParamGradientNodeCount(String label, Runnable run) {
    assumeTrue(Boolean.getBoolean(INC_18B_PROPERTY),
        "set -D" + INC_18B_PROPERTY + "=true to measure INC-18b184531d33, alone, memory-capped");
    run.run();
  }

  /** {@code c} run on {@code lane} (every {@link #runOnLane} check), and the TensorOp counts its dispatch emitted. */
  private static Map<String, Long> countsOnLane(LaneUnderTest lane, Case c, String context) {
    List<Map<String, Long>> lines = emittedCounts(lane, c.op, runOnLane(lane, c));
    assertFalse(lines.isEmpty(), context + ": lane " + lane + " published no EMITTED_COUNTS line for " + c.op);
    // The probe's dry run and the real emission of one dispatch, or its cached reuse: one record each, so one count.
    for (Map<String, Long> other : lines)
      assertEquals(lines.get(0), other, context + ": EMITTED_COUNTS lines of one dispatch disagree: " + lines);
    System.out.println("INC-831c17766a23 " + context + " EMITTED_COUNTS " + lines.get(0));
    return lines.get(0);
  }

  /**
   * One TensorOp's count as count(P) = A + B*P + C*log2(P) over {@link #NODE_COUNT_EXTENTS}, solved exactly: B*P is
   * the expanded folds' chunk frontier (expandedPass halves the chunk axis to P/W chunks, P/W - 1 HALVES per stream),
   * C*log2(P) the GATHER_ROW tree (gatherRowOf: two HALVES and two SELECTs per level), A every extent-independent
   * node (foldTrees' log2(W) levels, a whole ordered fold's one fold, KernelTemplates.h). Returns {A, B, C}; fails
   * unless the fit is exact and integral, which no count growing faster than P leaves.
   */
  private static double[] nodeCountFit(Map<Integer, Map<String, Long>> curve, String token, String context) {
    long p0 = NODE_COUNT_EXTENTS[0], p1 = NODE_COUNT_EXTENTS[1], p2 = NODE_COUNT_EXTENTS[2];
    long h0 = curve.get((int) p0).getOrDefault(token, 0L);
    long h1 = curve.get((int) p1).getOrDefault(token, 0L);
    long h2 = curve.get((int) p2).getOrDefault(token, 0L);
    long d1 = h1 - h0;
    long d2 = h2 - h1;
    // Each step quadruples P and adds two levels: d1 = 3*p0*B + 2C, d2 = 3*p1*B + 2C.
    long bNumerator = d2 - d1;
    long bDenominator = 3 * (p1 - p0);
    double b = bNumerator / (double) bDenominator;
    double levels = (d1 - 3 * p0 * b) / 2.0;
    double a = h0 - p0 * b - (Long.numberOfTrailingZeros(p0)) * levels;
    String raw = context + " " + token + " counts " + h0 + "/" + h1 + "/" + h2 + " at P=" + p0 + "/" + p1 + "/" + p2
        + " (A=" + a + ", B=" + b + ", C=" + levels + ")";
    System.out.println("INC-831c17766a23 " + raw);
    assertTrue(b >= 0, raw + ": the count shrinks as P grows");
    assertTrue(levels >= 0, raw + ": a negative log2(P) term -- the count is not A + B*P + C*log2(P)");
    assertEquals(0, (3 * p0 * bNumerator) % bDenominator, raw + ": B*P is not a whole number of nodes");
    assertEquals(levels, Math.rint(levels), 0.0, raw + ": C is not a whole number of nodes per level");
    return new double[] {a, b, levels};
  }

  /** One lane's TensorOp counts for distillation_kl_loss at every {@link #NODE_COUNT_EXTENTS} class extent. */
  private static Map<Integer, Map<String, Long>> nodeCountCurve(LaneUnderTest lane) {
    Map<Integer, Map<String, Long>> curve = new TreeMap<>();
    for (int classes : NODE_COUNT_EXTENTS) {
      Case c = distillationAtExtent(classes);
      curve.put(classes, countsOnLane(lane, c, c.label(lane.coverageEngineName) + " at " + classes + " classes"));
    }
    return curve;
  }

  /**
   * INC-831c17766a23's node-count curve, read from the EMITTED_COUNTS witness: distillation_kl_loss's MAX, SUM and
   * GATHER_ROW folds over P = 2^10, 2^12, 2^14 classes, first on MLX, then on OpenVINO as the second lane. On MLX a
   * SUM fold is the lane's whole ordered fold (wholeOrderedPass): its HALVES are foldTrees' log2(W), constant in P.
   * A MAX fold walks the chunk frontier (expandedPass): P/W - 1 + log2(W). OpenVINO walks the frontier for every
   * fold. So MLX's per-class HALVES rate B is below OpenVINO's, and both lanes' GATHER_ROW tree (C per level) is the
   * same central composition.
   */
  @Test
  public void distillationKlLossEmittedCounts() {
    Map<Integer, Map<String, Long>> mlx = nodeCountCurve(LaneUnderTest.MLX);
    double[] mlxHalves = nodeCountFit(mlx, "tensor/HALVES", "MLX");
    double[] mlxSelect = nodeCountFit(mlx, "tensor/SELECT", "MLX");
    assumeTrue(LaneUnderTest.OPENVINO.runnableHere(),
        "OpenVINO, the second lane of the INC-831c17766a23 curve, cannot run here; MLX's curve held");
    Map<Integer, Map<String, Long>> ov = nodeCountCurve(LaneUnderTest.OPENVINO);
    double[] ovHalves = nodeCountFit(ov, "tensor/HALVES", "OpenVINO");
    double[] ovSelect = nodeCountFit(ov, "tensor/SELECT", "OpenVINO");
    assertTrue(mlxHalves[1] < ovHalves[1], "MLX's HALVES per class (" + mlxHalves[1] + ") is not below OpenVINO's ("
        + ovHalves[1] + "): MLX's SUM folds walk a chunk frontier instead of its whole ordered fold");
    assertTrue(mlxSelect[1] <= ovSelect[1], "MLX's SELECTs per class (" + mlxSelect[1] + ") exceed OpenVINO's ("
        + ovSelect[1] + ")");
    assertEquals(ovHalves[2], mlxHalves[2], 0.0, "the GATHER_ROW tree's HALVES per level differ between MLX and "
        + "OpenVINO, which run the same central gatherRowOf");
    assertEquals(ovSelect[2], mlxSelect[2], 0.0, "the GATHER_ROW tree's SELECTs per level differ between MLX and "
        + "OpenVINO, which run the same central gatherRowOf");
  }

  /**
   * INC-831c17766a23's RSS proxy: distillation_kl_loss over [4, 2^20] on MLX finishes and is bit-equal to native.
   * Run it alone, under a memory cap: {@code -Dtest=KernelPrimitiveValueTest#distillationKlLossRssProxy
   * -Dkernel.primitive.rssProxy=true}. Skipped otherwise, so no batch carries a 2^20-class graph.
   */
  @Test
  public void distillationKlLossRssProxy() {
    assumeTrue(Boolean.getBoolean(RSS_PROXY_PROPERTY),
        "set -D" + RSS_PROXY_PROPERTY + "=true to run the INC-831c17766a23 [4, 2^20] RSS proxy, alone, memory-capped");
    Case c = distillationAtExtent(1 << 20);
    countsOnLane(LaneUnderTest.MLX, c, c.label(LaneUnderTest.MLX.coverageEngineName) + " at " + (1 << 20) + " classes");
  }

  /** NativeDynamicShapePlan.cpp buildSegments' line for a slot no candidate lane admits. */
  private static final Pattern PLANNER_UNADMITTED = Pattern.compile("slot \\d+ op '([^']+)' unadmitted by .*");

  /**
   * The planner's last reason for leaving {@code opName} out of every lane's segments, read from
   * the SEGMENT events of {@code diagnosticsJson}; null when it gave none. The provisional pass,
   * made before any shape is recorded, declines every slot for that alone and is not a reason.
   */
  private static String plannerUnadmitted(String diagnosticsJson, String opName) {
    JsonObject report = new JsonParser().parse(diagnosticsJson).getAsJsonObject();
    if (!report.has("events")) return null;
    String reason = null;
    for (JsonElement element : report.getAsJsonArray("events")) {
      JsonObject event = element.getAsJsonObject();
      if (!event.has("message")) continue;
      String message = event.get("message").getAsString();
      Matcher m = PLANNER_UNADMITTED.matcher(message);
      if (!m.matches() || !opName.equalsIgnoreCase(m.group(1)) || message.endsWith("has no recorded shape")) continue;
      reason = message;
    }
    return reason;
  }

  private static String laneDidNotEmit(LaneUnderTest lane, DspHandle handle, String opName) {
    List<String> seen = new ArrayList<>();
    for (int i = 0; i < handle.numSegments(); i++) {
      String backend = handle.segmentCompiledBackend(i);
      boolean owned = lane.strategy == LaneUnderTest.RanInLaneStrategy.FORCED_MODE_AUDIT
          || (backend != null && (backend.contains(lane.tag) || lane.ownsCompiledSegment(backend)));
      JsonObject audit = new JsonParser().parse(handle.segmentCompilationAudit(i)).getAsJsonObject();
      if (!audit.has("operations")) continue;
      for (JsonElement element : audit.getAsJsonArray("operations")) {
        JsonObject op = element.getAsJsonObject();
        if (!opName.equalsIgnoreCase(op.get("opName").getAsString())) continue;
        boolean compiled = op.has("wasCompiled") && op.get("wasCompiled").getAsBoolean()
            && !(op.has("isNativeHandled") && op.get("isNativeHandled").getAsBoolean());
        if (owned && compiled) return null;
        seen.add("segment " + i + " (" + backend + "): " + op);
      }
    }
    return seen.isEmpty()
        ? "lane " + lane + " did not emit '" + opName + "': no segment audit carries it"
        : "lane " + lane + " did not emit '" + opName + "': " + String.join("; ", seen);
  }

  /**
   * Null when {@code opName}'s slot sits in a segment {@code lane} owns and the lane takes it there,
   * either compiled by the lane or run as the lane's own native region (the audit's
   * {@code isNativeHandled}, an ADR-0141 SUPPLY). Otherwise the reason. Ownership is
   * {@link #laneDidNotEmit}'s rule. This is real admission of the op itself, which
   * {@link #attemptRealAdmission} compares with the census. laneDidNotEmit is narrower: it asks
   * whether the lane emitted the op, and a native region does not count.
   */
  private static String laneDidNotTake(LaneUnderTest lane, DspHandle handle, String opName) {
    List<String> seen = new ArrayList<>();
    for (int i = 0; i < handle.numSegments(); i++) {
      String backend = handle.segmentCompiledBackend(i);
      boolean owned = lane.strategy == LaneUnderTest.RanInLaneStrategy.FORCED_MODE_AUDIT
          || (backend != null && (backend.contains(lane.tag) || lane.ownsCompiledSegment(backend)));
      JsonObject audit = new JsonParser().parse(handle.segmentCompilationAudit(i)).getAsJsonObject();
      if (!audit.has("operations")) continue;
      for (JsonElement element : audit.getAsJsonArray("operations")) {
        JsonObject op = element.getAsJsonObject();
        if (!opName.equalsIgnoreCase(op.get("opName").getAsString())) continue;
        boolean compiled = op.has("wasCompiled") && op.get("wasCompiled").getAsBoolean();
        boolean nativeRegion = op.has("isNativeHandled") && op.get("isNativeHandled").getAsBoolean();
        if (owned && (compiled || nativeRegion)) return null;
        seen.add("segment " + i + " (" + backend + "): " + op);
      }
    }
    return seen.isEmpty()
        ? "lane " + lane + " did not take '" + opName + "': no segment audit carries it"
        : "lane " + lane + " did not take '" + opName + "': " + String.join("; ", seen);
  }

  // ── Catalog-driven contraction tolerance ─────────────────────────────────────

  /** {@link KernelCatalogConstruction#parseBuildRows}/{@link KernelCatalogConstruction#parseMatmulRows}/
   *  {@link KernelCatalogConstruction#parseBuildScalars}, parsed once from the live native catalog
   *  report and cached by row name -- the same data {@link KernelCatalogComparison#assertOutputMatches}
   *  dispatches a catalog row's own comparison policy on. */
  private static Map<String, BuildRow> catalogBuilds;
  private static Map<String, MatmulRow> catalogMatmuls;
  private static Map<String, List<ScalarRow>> catalogScalars;
  private static Map<String, SampleArgs> catalogSamples;

  /** The one row whose lane cells the row sweep below also computes. The three tables parsed from
   *  its report are whole-catalog whichever rows it names: the COVERAGE_BUILD* lines
   *  (formatKernelBuildCoverageReport) and the CONTRACT_ROW inventory are rendered for every
   *  registered row with no lane admission. {@link #catalogContractionRowFor} acts on MATMUL rows
   *  only, so matmul is the row named. */
  private static final String CATALOG_BUILD_REPORT_ROW = "matmul";

  private static synchronized void ensureCatalogParsed() {
    if (catalogBuilds != null) return;
    // Not kernelSpecCatalogReport(): that is the whole lane census (every lane x row x dtype
    // admission, minutes of single-threaded CPU), and every floating-output case reaches this
    // through assertValues, so the first compared case of the JVM paid for it.
    String report = Nd4j.getNativeOps().kernelSpecRowSweepReport(CATALOG_BUILD_REPORT_ROW);
    assertFalse(report.startsWith("ROW_SWEEP_ERROR"), "row sweep of " + CATALOG_BUILD_REPORT_ROW + ": " + report);
    catalogBuilds = KernelCatalogConstruction.parseBuildRows(report);
    assertTrue(catalogBuilds.containsKey(CATALOG_BUILD_REPORT_ROW),
        "kernelSpecRowSweepReport() carries no COVERAGE_BUILD line for " + CATALOG_BUILD_REPORT_ROW);
    catalogMatmuls = KernelCatalogConstruction.parseMatmulRows(report);
    catalogScalars = KernelCatalogConstruction.parseBuildScalars(report);
    catalogSamples = KernelCatalogConstruction.parseSampleArgs(report);
  }

  /**
   * {@code opName}'s own {@link CatalogRow} when {@link KernelCatalogComparison#isContractionCategory}
   * says it routes through a contraction-tolerant bound AND this table can safely rebuild that
   * bound's own magnitude probe from a {@code Case}'s plain operand list -- true today only for a
   * MATMUL row (two GEMM operands, exactly what {@link #operandsOf} already provides). A
   * CONVOLUTION-category row (conv2d) IS flagged a contraction by that same shared decision, but
   * stays {@code null} (exact comparison) here: {@link KernelCatalogComparison}'s own convolution
   * bound re-runs the row with its real iArgs/bArgs (kernel size, strides, padding, data format),
   * which this table has no per-case record of -- building it from the catalog's own generic
   * defaults could silently reconstruct a DIFFERENT convolution than the one actually under test.
   * conv2d's one row here (TENSOR/POSITIONS) uses a 1x1 kernel, K=1 per output element, nothing to
   * reassociate, so exact comparison is already sound for it; a future CONVOLUTION-category row
   * with a real multi-element contraction would need this table to carry its own iArgs/bArgs first.
   */
  private static CatalogRow catalogContractionRowFor(DataType dtype, String opName) {
    ensureCatalogParsed();
    BuildRow build = catalogBuilds.get(opName);
    if (build == null || !KernelCatalogComparison.isContractionCategory(build.category, build.row)
        || !"MATMUL".equals(build.category)) {
      return null;
    }
    List<ScalarRow> scalars = catalogScalars.getOrDefault(opName, Collections.emptyList());
    // The row's own sample: its call's tArgs are native's probe slot's (KernelCatalogConstruction#tArgDefaultsFor).
    return new CatalogRow(null, dtype, build, scalars, Collections.emptyList(), Collections.emptyList(), null,
        Collections.emptyList(), catalogMatmuls.get(opName), catalogSamples.getOrDefault(opName, SampleArgs.NONE));
  }

  /**
   * {@code c}'s own MATMUL output, held to ADR-0141's reassociation-tolerant contraction bound
   * (derived from {@code c}'s real operands at their real layout, including F-order/stepped/offset)
   * through {@link KernelCatalogComparison#assertOutputMatches} -- the SAME catalog-driven decision
   * and bound math every other MATMUL-category row in this harness already uses.
   */
  private static void assertContractionValues(String context, Case c, CatalogRow catalogRow, double[] expected,
                                               INDArray actual) {
    INDArray[] inputs = operandsOf(c);
    INDArray expectedArr = Nd4j.createFromArray(expected).reshape(actual.shape()).castTo(actual.dataType());
    KernelCatalogComparison.assertOutputMatches(catalogRow, context, inputs, expectedArr, actual, 0);
  }

  /**
   * A {@link Case#contractsThenAdds} row's output: {@code matmul(in0, in1) + in2}. A vendor lane's
   * GEMM sums the K products in its own order (measured on FLOAT at K=5: native's value is the
   * sequential separate sum, oneDNN Graph's and OpenVINO's are FMA sums in other orders, one ulp
   * apart), so the row is held to the same ADR-0141 bound a MATMUL row is, with {@code in2} as the
   * addend the bound rounds once more -- the exact rule below it would hold only without a GEMM.
   */
  private static void assertContractThenAddValues(String context, Case c, double[] expected, INDArray actual) {
    INDArray[] inputs = operandsOf(c);
    INDArray addend = Nd4j.zeros(DataType.DOUBLE, actual.shape()).addiRowVector(inputs[2].castTo(DataType.DOUBLE));
    INDArray bound = MatmulContractionBound.bound(inputs[0], inputs[1], false, false, false, 1.0,
        MatmulContractionBound.unitRoundoff(actual.dataType()), addend);
    INDArray expectedArr = Nd4j.createFromArray(expected).reshape(actual.shape()).castTo(actual.dataType());
    MatmulContractionBound.assertWithin(context + " (K=" + inputs[0].size(1) + ", contraction then add)",
        expectedArr, actual, bound);
  }

  /**
   * The axes of {@code operand} a single-row reduction case folded, read from the case's own shapes: a one-element
   * result folds every axis ({@code x.sum()}); otherwise the result keeps the operand's leading extents and folds the
   * rest ({@code x.sum(1)} of a {@code [3, n]} operand folds axis 1). FAILS for a result that is neither, since the case
   * then states no folded axes this harness can read.
   */
  private static long[] foldedAxesOf(String context, Case c, INDArray operand, INDArray result) {
    long[] in = operand.shape();
    long[] explicit = realCallOf(c).getIArgs();
    if (explicit != null && explicit.length > 0) {
      long[] dims = new long[explicit.length];
      for (int i = 0; i < explicit.length; i++) dims[i] = explicit[i] < 0 ? explicit[i] + in.length : explicit[i];
      return dims;
    }
    long[] out = result.shape();
    int kept;
    if (result.length() == 1) {
      kept = 0;
    } else {
      kept = out.length;
      boolean prefix = kept <= in.length;
      for (int d = 0; prefix && d < kept; d++) prefix = in[d] == out[d];
      if (!prefix)
        fail(context + ": a reduction result of shape " + Arrays.toString(out) + " is no leading prefix of its operand "
            + Arrays.toString(in) + ", so its folded axes cannot be read off the case");
    }
    long[] dims = new long[in.length - kept];
    for (int d = kept; d < in.length; d++) dims[d - kept] = d;
    return dims;
  }

  private static DynamicCustomOp eagerOpOf(Case c) {
    if (c.memberRows().size() != 1) return null;
    try (SameDiff sd = SameDiff.create()) {
      SDVariable out = c.build.apply(sd, placeholders(sd, c));
      DifferentialFunction fn = sd.getVariableOutputOp(out.name());
      if (!(fn instanceof DynamicCustomOp)) return null;
      DynamicCustomOp src = (DynamicCustomOp) fn;
      SDVariable[] args = src.args();
      INDArray[] fed = operandsOf(c);
      INDArray[] inputs = new INDArray[args.length];
      for (int i = 0; i < args.length; i++) {
        int idx = placeholderIndex(args[i].name());
        if (idx >= 0 && idx < fed.length) {
          inputs[i] = fed[idx];
        } else {
          INDArray constant = args[i].getArr();
          if (constant == null) return null;
          inputs[i] = constant;
        }
      }
      DynamicCustomOp op = DynamicCustomOp.builder(src.opName()).addInputs(inputs).build();
      if (src.iArgs() != null && src.iArgs().length > 0) op.addIArgument(src.iArgs());
      if (src.tArgs() != null && src.tArgs().length > 0) op.addTArgument(src.tArgs());
      if (src.bArgs() != null && src.bArgs().length > 0) op.addBArgument(src.bArgs());
      if (src.dArgs() != null && src.dArgs().length > 0) op.addDArgument(src.dArgs());
      return op;
    }
  }

  /** The real operand arrays {@code c} feeds its op, in declared order, at {@code c}'s own layout
   *  ({@link #feeds}, keyed by placeholder name, reindexed back to position). */
  private static INDArray[] operandsOf(Case c) {
    Map<String, INDArray> feeds = feeds(c);
    INDArray[] inputs = new INDArray[c.inputs.length];
    for (int i = 0; i < inputs.length; i++) inputs[i] = feeds.get("in" + i);
    return inputs;
  }

  // ── Assertion ─────────────────────────────────────────────────────────────

  /** Native against its own expectation: no lane, so no lane-declared bound. */
  private static void assertValues(String context, Case c, double[] expected, INDArray actual) {
    assertValues(context, null, c, expected, actual);
  }

  private static void assertValues(String context, LaneUnderTest lane, Case c, double[] expected, INDArray actual) {
    DataType outputType = outputTypeOf(c);
    assertEquals(outputType, actual.dataType(), context + ": output dtype");
    assertEquals(expected.length, actual.length(), context + ": output length");
    // A MATMUL-category primitive (matmul): native's own BLAS dispatch, and every vendor lane's own
    // GEMM, may legitimately sum the row's K products in a different order than the C-order call
    // `expected` came from (proven at F-order/stepped operand layouts, where BLAS dispatches a
    // different Trans/NoTrans micro-kernel) -- held to ADR-0141's contraction bound instead of this
    // method's own exact rule below, which is sound only where no such reassociation freedom
    // exists. Integer contractions have no rounding to tolerate and stay on the exact path below;
    // see catalogContractionRowFor's own doc for why a CONVOLUTION-category primitive (conv2d)
    // stays exact here too.
    if (outputType.isFPType() && !actual.isEmpty()) {
      if (c.contractsThenAdds()) {
        assertContractThenAddValues(context, c, expected, actual);
        return;
      }
      CatalogRow catalogRow = catalogContractionRowFor(outputType, c.op);
      if (catalogRow != null) {
        assertContractionValues(context, c, catalogRow, expected, actual);
        return;
      }
      // A row the lane composes from a transcendental the catalog declares within the ADR-0141
      // not-significant bound (NumericsPermission.h; CONTRACT_ROW_ULP in the catalog inventory)
      // is held to that declared bound, by the comparison every catalog-row suite uses for it.
      // A delegation lane's own vendor op (OpenVINO's ov::op::v0::Exp for EXP) is admitted only
      // under the approximate-transcendental permission and declares no bound, so its row falls
      // through to the exact rule below, as does any row with no declared bound on this lane.
      // Special values stay exact where a bound applies.
      if (lane != null) {
        INDArray expectedArr = Nd4j.createFromArray(expected).reshape(actual.shape()).castTo(actual.dataType());
        // A native-defined reduction on a lane whose declared fold order does not owe native its bits (FoldUlpBounds.h
        // ENGINE_FOLD_ORDER, ADR-0184 decision 5) is held to FoldUlp's ceiling at the fold's own length, by the rule
        // the catalog suites apply to the same row; a native-ordered lane keeps the exact rule below. One member only:
        // a chain's folded operand is an intermediate this harness holds no array for.
        if (c.expected == null && c.memberRows().size() == 1
            && KernelCatalogComparison.isLaneReductionFold(lane.coverageEngineName, c.row(), outputType)) {
          INDArray operand = operandsOf(c)[0];
          if (!operand.isEmpty()) {
            KernelCatalogComparison.assertLaneReductionFold(lane.coverageEngineName, c.row(), context, operand,
                foldedAxesOf(context, c, operand, actual), expectedArr, actual);
            return;
          }
        }
        if (c.expected == null && c.memberRows().size() == 1
            && KernelCatalogComparison.isLaneSoftmaxFold(lane.coverageEngineName, c.row(), outputType)) {
          INDArray operand = operandsOf(c)[0];
          KernelCatalogComparison.assertLaneSoftmaxFold(lane.coverageEngineName, context, operand, expectedArr, actual);
          return;
        }
        if (KernelCatalogComparison.assertWithinDeclaredLaneBound(lane, c.memberRows(), context, expectedArr, actual,
            () -> eagerOpOf(c)))
          return;
      }
    }
    List<String> wrong = new ArrayList<>();
    if (c.expected == null && isInteger(outputType)) {
      // A double holds an integer exactly only below 2^53 (and a UINT64 near 2^64 rounds to a
      // double no integer type holds): a native-defined integer row compares native's exact bits.
      expectedOf(c);
      long[] want = NATIVE_LONGS.get(c.contiguous().cacheKey(NATIVE));
      long[] have = longsOf(actual);
      for (int i = 0; i < have.length; i++) {
        if (want[i] != have[i])
          wrong.add("[" + i + "] inputs=" + inputsAt(c, i) + " expected bits=" + Long.toUnsignedString(want[i])
              + " actual bits=" + Long.toUnsignedString(have[i]));
      }
    } else {
      double[] got = valuesOf(actual);
      // The expected value as the output storage holds it: a result the
      // storage cannot represent exactly (exp's clamped expf(-88)) is compared
      // at the storage's own rounding, never at double precision.
      double[] stored = expected.length == 0 ? expected
          : Nd4j.createFromArray(expected).castTo(outputType).castTo(DataType.DOUBLE).toDoubleVector();
      for (int i = 0; i < got.length; i++) {
        double e = stored[i];
        double a = got[i];
        boolean same = Double.isNaN(e) ? Double.isNaN(a) : Double.compare(e, a) == 0;
        if (!same) wrong.add("[" + i + "] inputs=" + inputsAt(c, i) + " expected=" + e + " actual=" + a);
      }
    }
    if (!wrong.isEmpty()) fail(context + ": " + wrong.size() + " wrong element(s):\n  " + String.join("\n  ", wrong));
  }

  private static String inputsAt(Case c, int i) {
    StringBuilder sb = new StringBuilder("(");
    for (int k = 0; k < c.inputs.length; k++) {
      if (k > 0) sb.append(", ");
      sb.append(i < c.inputs[k].length ? Double.toString(c.inputs[k][i]) : "-");
    }
    return sb.append(')').toString();
  }
}
