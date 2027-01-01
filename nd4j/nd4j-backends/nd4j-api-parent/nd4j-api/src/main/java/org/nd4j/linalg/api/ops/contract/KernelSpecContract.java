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
package org.nd4j.linalg.api.ops.contract;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collection;
import java.util.Collections;
import java.util.EnumSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeSet;
import java.util.concurrent.ConcurrentHashMap;
import java.util.function.Supplier;
import lombok.Getter;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.serde.json.JsonMappers;
import org.nd4j.shade.jackson.databind.JsonNode;

/**
 * A structured, queryable view of one native libnd4j KernelSpec op-contract row (name, aliases,
 * identity, category, every {@link OpSignature} dtype variant, and its scalar/iArg/literal-int
 * parameters), so a translation backend (ONNX/TF import, or any other caller) can ask what a
 * native op expects instead of re-deriving it or guessing.
 *
 * <p>The underlying data comes from exactly one native source -- {@code
 * NativeOps#kernelSpecContractReport()}, which itself is one walk of the native {@code
 * KernelSpecRegistry::all()} -- parsed once per JVM and cached by {@link #allContracts()}. This
 * class never maintains its own copy of op/dtype knowledge; it is a read-only projection of the
 * native registry.
 */
@Getter
public final class KernelSpecContract {
  private final String name;
  private final List<String> aliases;
  private final String identity;
  private final String category;
  private final long descriptorHash;
  private final int legacyFamily;
  private final int legacyOpNum;
  private final int numInputs;
  private final boolean hasBody;
  private final List<OpSignature> signatures;
  private final List<ScalarParam> scalars;
  private final List<IArgParam> iArgs;
  private final List<LiteralIntInput> literalIntInputs;
  /**
   * The row's effective dtype universe (libnd4j {@code effectiveKernelSpecDtypes}): the one mask
   * every coverage sweep and admission uses. Present for every row, including those whose {@link
   * #getSignatures()} is empty.
   */
  private final Set<DataType> dtypes;
  /**
   * The output count the row's operation declares, or {@code -1} when it is decided per call;
   * see {@link #isRuntimeOutputCount()}.
   */
  private final int numOutputs;
  /** True when the real output count depends on the call (iArgs, operand shapes or width). */
  private final boolean runtimeOutputCount;
  /**
   * One entry per output of a multi-output body, output 0 first. Empty means a single output over
   * the index space.
   */
  private final List<OutputSpec> outputs;
  /**
   * One alignment name per input (libnd4j {@code KernelOperandAlignment}). Empty means every input
   * is {@code TRAILING}; use {@link #alignmentOf(int)}.
   */
  private final List<String> alignments;
  /** The input that supplies the iteration domain, or {@code -1} when output 0 does. */
  private final int indexSpaceInput;
  /** The REDUCTION argument convention, or {@code null} for every other category. */
  private final ReduceArgs reduceArgs;
  /** The variadic fold's per-arity types, or {@code null} when the row is not a variadic fold. */
  private final VariadicSpec variadic;
  /** The row's own census sample: one shape per operand; empty when the row declares none (ADR-0194). */
  private final List<long[]> sampleInputShapes;
  /**
   * The row's alternative census sample sets, set {@code i} the call census row token {@code "<row>@alt<i>"} is
   * about: the row's call at other extents, or a longer call that passes optional operands (ADR-0194 section 6e).
   */
  private final List<List<long[]>> alternativeSampleInputShapes;
  /** How many RowGraphs the row declares (its composite and its alternatives); 0 for a row with none. */
  private final int rowGraphs;
  /**
   * The integer argument whose value native's shape function returns as output 0's type (cast's and bitcast's target,
   * ggml_dequantize's outputDtype; libnd4j {@code nativeCoverageOutputTypeArgument}), or {@code null} when no integer
   * argument types output 0.
   */
  private final OutputTypeArgument outputTypeArgument;

  private KernelSpecContract(
      String name,
      List<String> aliases,
      String identity,
      String category,
      long descriptorHash,
      int legacyFamily,
      int legacyOpNum,
      int numInputs,
      boolean hasBody,
      List<OpSignature> signatures,
      List<ScalarParam> scalars,
      List<IArgParam> iArgs,
      List<LiteralIntInput> literalIntInputs,
      Set<DataType> dtypes,
      int numOutputs,
      boolean runtimeOutputCount,
      List<OutputSpec> outputs,
      List<String> alignments,
      int indexSpaceInput,
      ReduceArgs reduceArgs,
      VariadicSpec variadic,
      List<long[]> sampleInputShapes,
      List<List<long[]>> alternativeSampleInputShapes,
      int rowGraphs,
      OutputTypeArgument outputTypeArgument) {
    this.name = name;
    this.aliases = Collections.unmodifiableList(aliases);
    this.identity = identity;
    this.category = category;
    this.descriptorHash = descriptorHash;
    this.legacyFamily = legacyFamily;
    this.legacyOpNum = legacyOpNum;
    this.numInputs = numInputs;
    this.hasBody = hasBody;
    this.signatures = Collections.unmodifiableList(signatures);
    this.scalars = Collections.unmodifiableList(scalars);
    this.iArgs = Collections.unmodifiableList(iArgs);
    this.literalIntInputs = Collections.unmodifiableList(literalIntInputs);
    this.dtypes = Collections.unmodifiableSet(dtypes);
    this.numOutputs = numOutputs;
    this.runtimeOutputCount = runtimeOutputCount;
    this.outputs = Collections.unmodifiableList(outputs);
    this.alignments = Collections.unmodifiableList(alignments);
    this.indexSpaceInput = indexSpaceInput;
    this.reduceArgs = reduceArgs;
    this.variadic = variadic;
    this.sampleInputShapes = Collections.unmodifiableList(sampleInputShapes);
    this.alternativeSampleInputShapes = Collections.unmodifiableList(alternativeSampleInputShapes);
    this.rowGraphs = rowGraphs;
    this.outputTypeArgument = outputTypeArgument;
  }

  /** @return input {@code input}'s alignment name; {@code "TRAILING"} when the row states none. */
  public String alignmentOf(int input) {
    return input < alignments.size() ? alignments.get(input) : "TRAILING";
  }

  /**
   * The signatures that describe a call with {@code arity} inputs: this row's own {@link
   * #getSignatures()}, or, for a variadic fold (whose {@code signatures} is empty by native
   * validation), each variadic family signature widened to {@code arity}. Empty for a variadic
   * fold called below its minimum arity, and for a row that states no signature at all.
   */
  private List<OpSignature> signaturesFor(int arity) {
    if (variadic == null) return signatures;
    if (arity < variadic.getMinInputs()) return Collections.emptyList();
    // Per family, the widest exported arity that does not exceed the call's: the family's own
    // statement of its leading positions, then widened by repeating its last position.
    Map<Integer, VariadicSignature> widest = new LinkedHashMap<>();
    for (VariadicSignature vs : variadic.getSignatures()) {
      if (vs.getArity() > arity) continue;
      VariadicSignature held = widest.get(vs.getFamily());
      if (held == null || held.getArity() < vs.getArity()) widest.put(vs.getFamily(), vs);
    }
    List<OpSignature> out = new ArrayList<>();
    for (VariadicSignature vs : widest.values()) out.add(vs.getSignature().atArity(arity));
    return out;
  }

  // ---- registry-wide query surface ------------------------------------------------------

  private static volatile Map<String, KernelSpecContract> cache;
  private static final Object CACHE_LOCK = new Object();

  /** Clears cached contract &amp; coverage tables after side-loading or unloading KernelSpec bundles. */
  public static void refresh() {
    synchronized (CACHE_LOCK) {
      cache = null;
    }
    synchronized (COVERAGE_CACHE_LOCK) {
      coverageStates.clear();
    }
  }

  /** @return opNameOrAlias's contract, or {@code null} if no KernelSpec row registers it. */
  public static KernelSpecContract contract(String opNameOrAlias) {
    return registry().get(opNameOrAlias);
  }

  /**
   * @return every registered contract, keyed by every name and alias it is reachable under (a
   *     row with aliases appears more than once, under the same instance).
   */
  public static Map<String, KernelSpecContract> allContracts() {
    return registry();
  }

  /**
   * @return the union, over every signature of opNameOrAlias's contract, of the dtypes accepted
   *     at input {@code position}. A variadic fold (whose {@code getSignatures()} is empty by
   *     native validation) answers from its per-arity {@link VariadicSpec}, every position being
   *     the family's shared type. A row that states no signature at all (a body-less CANONICAL
   *     row) answers with its effective dtype mask {@code getDtypes()} for every declared input
   *     position, so a row that has a dtype mask never answers empty. Empty when the op has no
   *     contract, or {@code position} lies past the row's declared inputs.
   */
  public static Set<DataType> acceptedInputTypes(String opNameOrAlias, int position) {
    KernelSpecContract c = contract(opNameOrAlias);
    if (c == null) return Collections.emptySet();
    EnumSet<DataType> out = EnumSet.noneOf(DataType.class);
    for (OpSignature sig : c.signaturesFor(position + 1)) {
      if (position < sig.getInputs().size()) out.addAll(sig.getInputs().get(position));
    }
    if (out.isEmpty() && c.signatures.isEmpty() && c.variadic == null && position >= 0 && position < c.numInputs)
      out.addAll(c.dtypes);
    return out;
  }

  /**
   * Resolves opNameOrAlias's output dtype for a call whose concrete, per-position input dtypes
   * are {@code inputs}, via the first covering signature's own {@code outputRule} -- mirroring
   * native exactly (KernelLaneCoverage.cpp's {@code kernelCoverageProbeOutputType} and its
   * multi-input generalization in NativeOps_dsp_shared.cpp's
   * {@code kernelSpecResolveOutputTypeFromInputs}):
   *
   * <ul>
   *   <li>{@code SAME_AS_INPUT0}: the result is {@code inputs[0]}, regardless of whether the
   *       other inputs differ -- that is what the rule means.
   *   <li>{@code ANY_IN_MASK} with exactly one member: the result is that member, regardless of
   *       the inputs -- a fixed output type.
   *   <li>{@code ANY_IN_MASK} containing {@code inputs[0]}, when every input shares one dtype:
   *       the result is that shared dtype. This does NOT fire for a genuinely mixed call (not
   *       every {@code inputs[i]} equal) even when the set happens to contain {@code inputs[0]}
   *       -- narrowing to one input's dtype while ignoring that the others differ is exactly the
   *       bug this method must not have.
   *   <li>Otherwise (a genuinely mixed call, or e.g. reduce_mean's integer/bool-input
   *       float-promotion rule): delegates to the native oracle ({@code
   *       NativeOps#kernelSpecResolveOutputTypeCode}) with the FULL input vector instead of just
   *       {@code inputs[0]}, since the JSON contract alone cannot resolve it and the native side
   *       must see every input to join them (ADR-0166 {@code DataTypeUtils::resultType}) rather
   *       than guess from one position.
   * </ul>
   *
   * <p>For a general binary-promotion question outside any specific op's contract, use {@link
   * DataType#resultType(DataType)} / {@link DataType#accumulator()} (ADR-0166) instead; those are
   * the join this method defers to native for, not a second copy of it.
   *
   * @throws IllegalArgumentException if opNameOrAlias has no contract, or no signature accepts
   *     {@code inputs}
   */
  public static DataType outputType(String opNameOrAlias, DataType... inputs) {
    KernelSpecContract c = contract(opNameOrAlias);
    if (c == null)
      throw new IllegalArgumentException("No KernelSpec contract registered for op '" + opNameOrAlias + "'");
    if (inputs == null || inputs.length == 0)
      throw new IllegalArgumentException("outputType requires at least one input DataType");
    List<OpSignature> covering = c.signaturesFor(inputs.length);
    if (c.signatures.isEmpty() && c.variadic == null) {
      // A row that states no signature (a body-less CANONICAL row) is bounded by its effective
      // dtype mask alone; the output follows the native oracle for the full input vector.
      for (DataType input : inputs) {
        if (!c.dtypes.contains(input))
          throw new IllegalArgumentException(
              "The dtype mask of '" + opNameOrAlias + "' " + c.dtypes + " does not admit inputs " + Arrays.toString(inputs));
      }
      int resolvedCode =
          Nd4j.getNativeOps().kernelSpecResolveOutputTypeCode(c.name, toCodes(inputs), inputs.length);
      if (resolvedCode < 0)
        throw new IllegalArgumentException(
            "Native could not resolve an output dtype for '" + opNameOrAlias + "' over " + Arrays.toString(inputs));
      return DataType.fromInt(resolvedCode);
    }
    for (OpSignature sig : covering) {
      if (!sig.accepts(inputs)) continue;
      if (sig.isSameAsInput0()) return inputs[0];
      Set<DataType> out = sig.getOutput();
      if (out.size() == 1) return out.iterator().next();
      if (out.contains(inputs[0]) && allSame(inputs)) return inputs[0];
      int resolvedCode =
          Nd4j.getNativeOps().kernelSpecResolveOutputTypeCode(c.name, toCodes(inputs), inputs.length);
      if (resolvedCode < 0)
        throw new IllegalArgumentException(
            "Native could not resolve an output dtype for '" + opNameOrAlias + "' over " + Arrays.toString(inputs));
      return DataType.fromInt(resolvedCode);
    }
    throw new IllegalArgumentException(
        "No signature of '" + opNameOrAlias + "' accepts inputs " + Arrays.toString(inputs));
  }

  /** True when every element of {@code inputs} equals {@code inputs[0]}. */
  private static boolean allSame(DataType[] inputs) {
    for (int i = 1; i < inputs.length; i++) if (inputs[i] != inputs[0]) return false;
    return true;
  }

  /** {@code inputs}, each converted via {@link DataType#toInt()}, in position order. */
  private static int[] toCodes(DataType[] inputs) {
    int[] codes = new int[inputs.length];
    for (int i = 0; i < inputs.length; i++) codes[i] = inputs[i].toInt();
    return codes;
  }

  private static Map<String, KernelSpecContract> registry() {
    Map<String, KernelSpecContract> local = cache;
    if (local != null) return local;
    synchronized (CACHE_LOCK) {
      if (cache == null) cache = parseAll(Nd4j.getNativeOps().kernelSpecContractReport());
      return cache;
    }
  }

  // ---- coverage census: per-(engine, row, dtype) admission -------------------------------

  /**
   * ADR-0202 Decision 6: everything native answered about coverage under ONE coverage-sweep state, the value of
   * {@code NativeOps#kernelSpecCoverageFingerprint} (the registered rows, the lane engines with their device profiles,
   * and every dispatch input: routing rules, numerics permissions, helper switches, Triton's compile scope, the
   * device-profile override). Native computes every census and section under its current state, so each answer lives
   * in the state it was computed in: a caller that changes the state reads that state's answers, never the previous
   * state's, and restoring the state finds its answers again.
   */
  private static final class CoverageState {
    final String fingerprint;
    /** The whole census, natively loaded or installed. */
    volatile CoverageCensus whole;
    /** Whether {@link #whole} was installed ({@link KernelSpecContract#installCoverageCensus}), not loaded natively. */
    volatile boolean wholeInstalled;
    /** Canonical row name -> that row's cells, for rows asked about before the whole census. */
    final Map<String, CoverageCensus> rows = new ConcurrentHashMap<>();
    /** Registered engine name -> that lane's census cells. */
    final Map<String, CoverageCensus> lanes = new ConcurrentHashMap<>();
    /** {@code "<engine>|<row>,<row>..."} (rows sorted) -> those rows' cells on that lane. */
    final Map<String, CoverageCensus> laneRows = new ConcurrentHashMap<>();
    /** Sorted comma-joined engines ({@code ""} for every lane) -> that runtime agreement report. */
    final Map<String, String> runtimeAgreement = new ConcurrentHashMap<>();
    /** Catalog section name -> that section's text. */
    final Map<String, String> catalogSections = new ConcurrentHashMap<>();

    CoverageState(String fingerprint) {
      this.fingerprint = fingerprint;
    }
  }

  /**
   * States retained, the least recently used beyond this dropped: native's kRetainedCoverageFingerprints
   * (KernelLaneCoverage.cpp), so a set/restore round trip finds its answers again and at most two whole censuses are
   * held.
   */
  private static final int RETAINED_COVERAGE_STATES = 2;
  private static final Object COVERAGE_CACHE_LOCK = new Object();
  private static final Map<String, CoverageState> coverageStates =
      new LinkedHashMap<String, CoverageState>(4, 0.75f, true) {
        @Override
        protected boolean removeEldestEntry(Map.Entry<String, CoverageState> eldest) {
          return size() > RETAINED_COVERAGE_STATES;
        }
      };
  private static final String COVERAGE_FINGERPRINT_ERROR = "KERNELSPEC_COVERAGE_FINGERPRINT_ERROR";

  /** The current coverage-sweep state's fingerprint; a native failure throws. */
  private static String coverageFingerprint() {
    String text = Nd4j.getNativeOps().kernelSpecCoverageFingerprint();
    if (text == null || text.isEmpty() || text.startsWith(COVERAGE_FINGERPRINT_ERROR))
      throw new IllegalStateException("The native kernelSpecCoverageFingerprint failed: "
          + (text == null ? "no text" : text.trim()));
    return text;
  }

  /** The caches of the current coverage-sweep state. */
  private static CoverageState coverageState() {
    String fingerprint = coverageFingerprint();
    synchronized (COVERAGE_CACHE_LOCK) {
      return coverageStates.computeIfAbsent(fingerprint, CoverageState::new);
    }
  }

  /**
   * {@code compute}'s answer for {@code state}: throws when the coverage-sweep state moved while native computed it
   * (another thread changed routing, helpers, numerics or a device profile meanwhile), so no answer is ever filed in a
   * state it was not computed in.
   */
  private static <T> T computedIn(CoverageState state, Supplier<T> compute) {
    T value = compute.get();
    if (!coverageFingerprint().equals(state.fingerprint))
      throw new IllegalStateException("The coverage-sweep dispatch state changed while native computed a coverage "
          + "census or catalog section, so no one state describes the answer; change routing, helpers, numerics or "
          + "device profiles only between coverage reads");
    return value;
  }
  private static final String RUNTIME_AGREEMENT_ERROR = "COVERAGE_RUNTIME_AGREEMENT_ERROR ";
  private static final String CATALOG_SECTION_ERROR = "KERNELSPEC_CATALOG_SECTION_ERROR ";
  private static final String OBSERVED_COVERAGE_ERROR = "COVERAGE_OBSERVED_ERROR ";

  /**
   * Parsed census cells by {@link #coverageKey}, and the rows whose cells are keyed by a (dtype, target)
   * pair: a row whose output type is a call argument (cast, bitcast, ggml_dequantize) has one cell per
   * pair, and no cell answers for its dtype alone.
   */
  private static final class CoverageCensus {
    final Map<String, CoverageCell> cells;
    final Set<String> keyedRows;
    /** The keyed rows with a call that passes no output-type argument (a free-dArg output row: norm, argmax, matmul):
     *  that call's cell also answers {@link #coverage(String, String, DataType)}. */
    final Set<String> untargetedKeyedRows;
    /** The census row tokens of the swept alternatives the document carries (a row report's "alternatives"). */
    final Set<String> alternatives;

    CoverageCensus(Map<String, CoverageCell> cells, Set<String> keyedRows, Set<String> untargetedKeyedRows,
        Set<String> alternatives) {
      this.cells = cells;
      this.keyedRows = keyedRows;
      this.untargetedKeyedRows = untargetedKeyedRows;
      this.alternatives = alternatives;
    }
  }

  private static CoverageCensus censusFor(KernelSpecContract c) {
    CoverageState state = coverageState();
    CoverageCensus census = state.whole;
    return census != null ? census : rowCensus(state, c);
  }

  /** The row's own census report: its cells and its swept alternatives' cells. */
  private static CoverageCensus rowCensus(KernelSpecContract c) {
    return rowCensus(coverageState(), c);
  }

  private static CoverageCensus rowCensus(CoverageState state, KernelSpecContract c) {
    return state.rows.computeIfAbsent(c.name,
        row -> computedIn(state, () -> parseCoverage(Nd4j.getNativeOps().kernelSpecRowCoverageCensusReport(row))));
  }

  /** A census row token resolved: the census holding its cells, and the token they are keyed by. */
  private static final class CensusToken {
    final CoverageCensus census;
    final String token;

    CensusToken(CoverageCensus census, String token) {
      this.census = census;
      this.token = token;
    }
  }

  /**
   * Resolves a census row token. A row name or alias resolves to its row's own cells. A swept alternative's
   * {@code "<row>@<selector>"} resolves to that alternative's cells, which only its row's census report carries
   * ({@code NativeOps#kernelSpecRowCoverageCensusReport}'s {@code "alternatives"}). The alternative is an
   * alternative extent set ({@code alt<i>}, ADR-0194) or one RowGraph of a row that declares several
   * ({@code graph...}, ADR-0141).
   *
   * @return null when the row has no contract
   * @throws IllegalArgumentException when the selector names no alternative the census sweeps of that row: a label
   *     must never read as "no cell", which callers take for a decline
   */
  private static CensusToken censusToken(String opNameOrAlias) {
    if (opNameOrAlias == null) return null;
    int at = opNameOrAlias.indexOf('@');
    KernelSpecContract c = contract(at > 0 ? opNameOrAlias.substring(0, at) : opNameOrAlias);
    if (c == null) return null;
    if (at <= 0) return new CensusToken(censusFor(c), c.name);
    String token = c.name + opNameOrAlias.substring(at);
    CoverageCensus census = rowCensus(c);
    if (!census.alternatives.contains(token))
      throw new IllegalArgumentException("'" + opNameOrAlias + "' names no swept alternative of row '" + c.name
          + "'; the census sweeps " + census.alternatives);
    return new CensusToken(census, token);
  }

  /**
   * Resolves the live coverage census's cell for engine's admission of opNameOrAlias at dtype --
   * the structured counterpart of {@code NativeOps#kernelSpecCatalogReport}'s own
   * {@code "COVERAGE <engine> <row> <dtype> <verdict> ..."} lines, backed by {@code
   * NativeOps#kernelSpecCoverageCensusReport} (the SAME admission predicate, re-rendered as
   * JSON). {@code opNameOrAlias} resolves through {@link #contract} to its row's canonical name
   * first, since the census keys every cell by the canonical row name only.
   *
   * <p>{@code opNameOrAlias} may also be a swept alternative's census row token
   * {@code "<row>@<selector>"}: an alternative extent set ({@code alt<i>}, ADR-0194), or one
   * RowGraph of a row that declares several ({@code graph...}, ADR-0141; {@link #selectedRowGraph}
   * names the one a call selects). A selector the census does not sweep throws.
   *
   * <p>Only that row's cells are computed ({@code NativeOps#kernelSpecRowCoverageCensusReport}):
   * the whole census runs every lane's admission for every row and dtype, which one cell does
   * not need. Once {@link #allCoverageCells} has loaded the whole census, the cell is read from
   * it.
   *
   * @return the cell, or {@code null} when the census has no cell for that combination (an
   *     unregistered op, an engine name the census does not carry, or a dtype the row never
   *     declared)
   * <p>A row whose output type is a free D_ARG(0) (norm, argmax, matmul; ADR-0141 2026-11-27) is
   * keyed by (dtype, target) too, but a call that passes no DArg is one of its calls: this answers
   * with that default call's cell.
   *
   * @throws IllegalArgumentException for a row whose output type is an integer call argument (cast,
   *     bitcast, ggml_dequantize): its cells are (dtype, target) pairs, every call names its target,
   *     and a lane's verdict on one target is not its verdict on another, so ask
   *     {@link #coverage(String, String, DataType, DataType)}
   */
  public static CoverageCell coverage(String opNameOrAlias, String engine, DataType dtype) {
    // The contract registry and the census both list every registered row, so an op with no
    // contract has no cell. Nor has a dtype without a native type code (COMPRESSED, UNKNOWN):
    // the census keys a cell by that code, and no row declares such a type.
    if (!hasNativeTypeCode(dtype)) return null;
    CensusToken t = censusToken(opNameOrAlias);
    if (t == null) return null;
    if (t.census.keyedRows.contains(t.token) && !t.census.untargetedKeyedRows.contains(t.token))
      throw new IllegalArgumentException("Row '" + t.token + "' is keyed by (dtype, target): its output type is a call"
          + " argument, so no cell answers for " + dtype + " alone; ask coverage(op, engine, dtype, target)");
    return t.census.cells.get(coverageKey(engine, t.token, dtype, null));
  }

  /**
   * The census cell of engine's admission of the call of opNameOrAlias that reads dtype and writes
   * output 0 at target -- for a row whose output type is a call argument (cast, bitcast,
   * ggml_dequantize), whose census cells are (dtype, target) pairs (the COVERAGE line spells the
   * cell "&lt;DTYPE&gt;&gt;&lt;TARGET&gt;", e.g. {@code F32>I64}).
   *
   * @return the cell, or {@code null} when the census has no cell for that combination (a pair
   *     native does not accept is not a cell)
   * @throws IllegalArgumentException for a row whose output type is not a call argument: its cells
   *     are its dtypes alone ({@link #coverage(String, String, DataType)})
   */
  public static CoverageCell coverage(String opNameOrAlias, String engine, DataType dtype, DataType target) {
    if (!hasNativeTypeCode(dtype) || !hasNativeTypeCode(target)) return null;
    CensusToken t = censusToken(opNameOrAlias);
    if (t == null) return null;
    if (!t.census.keyedRows.contains(t.token))
      throw new IllegalArgumentException("Row '" + t.token + "' is not keyed by (dtype, target): its output type is"
          + " not a call argument; ask coverage(op, engine, dtype)");
    return t.census.cells.get(coverageKey(engine, t.token, dtype, target));
  }

  /**
   * @return true exactly when {@link #coverage}'s verdict for (opNameOrAlias, engine, dtype) is
   *     {@code CENTRAL_TYPED_ADMISSION} -- engine's own typed-admission predicate accepts the
   *     call and would lower/translate it itself. {@code SUPPLY} (native supplies the row inside
   *     engine's segment instead of engine translating it) is a different, also-legitimate
   *     verdict {@link #coverage} still reports; this method does not count it as "admits".
   *     False (never an exception) when there is no cell at all.
   */
  public static boolean admits(String opNameOrAlias, String engine, DataType dtype) {
    CoverageCell cell = coverage(opNameOrAlias, engine, dtype);
    return cell != null && "CENTRAL_TYPED_ADMISSION".equals(cell.getVerdict());
  }

  /**
   * {@link #admits(String, String, DataType)} for a (dtype, target) keyed row: true exactly when
   * {@link #coverage(String, String, DataType, DataType)}'s verdict is {@code CENTRAL_TYPED_ADMISSION}.
   */
  public static boolean admits(String opNameOrAlias, String engine, DataType dtype, DataType target) {
    CoverageCell cell = coverage(opNameOrAlias, engine, dtype, target);
    return cell != null && "CENTRAL_TYPED_ADMISSION".equals(cell.getVerdict());
  }

  /**
   * @return true when the census keys opNameOrAlias's cells by (dtype, target) pairs -- its output type is a
   *     call argument (cast, bitcast, ggml_dequantize) -- so {@link #coverage(String, String, DataType, DataType)}
   *     answers for it and {@link #coverage(String, String, DataType)} does not; false for an unregistered op
   */
  public static boolean coverageKeyed(String opNameOrAlias) {
    CensusToken t = censusToken(opNameOrAlias);
    return t != null && t.census.keyedRows.contains(t.token);
  }

  /**
   * One call of a row as the planner's slot holds it, for {@link #selectedRowGraph}:
   * <ul>
   *   <li>each input's type and shape, and its integer values when the call holds them -- a graph
   *       constant or an external shape control, e.g. norm's axes tensor; null for runtime data;</li>
   *   <li>the call's floating-point and integer arguments;</li>
   *   <li>the types it writes its outputs at (a dtype dArg's output); a null entry leaves an output
   *       at the type native's shape function gives it.</li>
   * </ul>
   */
  @Getter
  public static final class RowCall {
    private final DataType[] inputTypes;
    private final long[][] inputShapes;
    private final long[][] inputValues;
    private final double[] tArgs;
    private final long[] iArgs;
    private final DataType[] outputTypes;

    public RowCall(DataType[] inputTypes, long[][] inputShapes, long[][] inputValues, double[] tArgs, long[] iArgs,
        DataType[] outputTypes) {
      if (inputTypes == null || inputShapes == null || inputValues == null || inputTypes.length != inputShapes.length
          || inputTypes.length != inputValues.length)
        throw new IllegalArgumentException(
            "RowCall: one type, one shape and one value list (null for runtime data) per input");
      for (int i = 0; i < inputTypes.length; i++) {
        if (!hasNativeTypeCode(inputTypes[i]))
          throw new IllegalArgumentException("RowCall: input " + i + " has no native type: " + inputTypes[i]);
        if (inputShapes[i] == null) throw new IllegalArgumentException("RowCall: input " + i + " has no shape");
      }
      this.inputTypes = inputTypes.clone();
      this.inputShapes = inputShapes.clone();
      this.inputValues = inputValues.clone();
      this.tArgs = tArgs == null ? new double[0] : tArgs.clone();
      this.iArgs = iArgs == null ? new long[0] : iArgs.clone();
      this.outputTypes = outputTypes == null ? new DataType[0] : outputTypes.clone();
    }
  }

  /** {@link #selectedRowGraph}'s and {@link #censusCellOfCall}'s answer. */
  @Getter
  public static final class RowGraphSelection {
    /** The census row token of the selected graph's cell; null when no graph takes the call. */
    private final String token;
    /** Why no graph takes the call (native runs it on every lane); null when one is selected. */
    private final String nativeReason;

    RowGraphSelection(String token, String nativeReason) {
      this.token = token;
      this.nativeReason = nativeReason;
    }

    /** True when a graph takes the call: {@code getToken()} names its census cell. */
    public boolean isSelected() {
      return token != null;
    }
  }

  /**
   * Which RowGraph the dispatcher selects for {@code call} of opNameOrAlias's row ({@code
   * NativeOps#kernelSpecSelectedRowGraph}, the precedence RowDispatchSelect.cpp's {@code
   * selectCompositeGraph} runs). A selected graph's token is its census row token, whose cell is the
   * lane verdict on that call: {@code "<row>@<selector>"} for a row that declares several graphs,
   * the row's own name for one that declares one. Nothing is selected when native refuses the call
   * or every graph declines it: native then runs the call on every lane.
   *
   * @throws IllegalArgumentException when opNameOrAlias has no contract
   * @throws IllegalStateException when native cannot decide: the row declares no RowGraph, or the
   *     call is not one its sample builder reproduces. Never a default graph.
   */
  public static RowGraphSelection selectedRowGraph(String opNameOrAlias, RowCall call) {
    KernelSpecContract c = contract(opNameOrAlias);
    if (c == null)
      throw new IllegalArgumentException("No KernelSpec contract registered for op '" + opNameOrAlias + "'");
    FlatCall f = new FlatCall(call);
    String answer = Nd4j.getNativeOps().kernelSpecSelectedRowGraph(c.name, f.typeCodes, f.shapes, f.ranks, f.values,
        f.valueCounts, f.typeCodes.length, call.tArgs, call.tArgs.length, call.iArgs, call.iArgs.length,
        f.outputCodes, f.outputCodes.length);
    if (answer != null && answer.startsWith("GRAPH ")) return new RowGraphSelection(answer.substring(6), null);
    if (answer != null && answer.startsWith("NATIVE ")) return new RowGraphSelection(null, answer.substring(7));
    throw new IllegalStateException("Native cannot decide which RowGraph of '" + c.name + "' a call selects: "
        + (answer == null ? "no answer" : answer.startsWith("-1 ") ? answer.substring(3) : answer));
  }

  /** A {@link RowCall} as the flat arrays native's call entries take (NativeOpsDsp.h kernelSpecSelectedRowGraph). */
  private static final class FlatCall {
    private final int[] typeCodes;
    private final int[] ranks;
    private final int[] valueCounts;
    private final long[] shapes;
    private final long[] values;
    private final int[] outputCodes;

    FlatCall(RowCall call) {
      int n = call.inputTypes.length;
      typeCodes = new int[n];
      ranks = new int[n];
      valueCounts = new int[n];
      int shapeWords = 0;
      int valueWords = 0;
      for (int i = 0; i < n; i++) {
        typeCodes[i] = call.inputTypes[i].toInt();
        ranks[i] = call.inputShapes[i].length;
        shapeWords += ranks[i];
        valueCounts[i] = call.inputValues[i] == null ? -1 : call.inputValues[i].length;
        valueWords += Math.max(0, valueCounts[i]);
      }
      shapes = new long[shapeWords];
      values = new long[valueWords];
      int shapeAt = 0;
      int valueAt = 0;
      for (int i = 0; i < n; i++) {
        System.arraycopy(call.inputShapes[i], 0, shapes, shapeAt, ranks[i]);
        shapeAt += ranks[i];
        if (call.inputValues[i] == null) continue;
        System.arraycopy(call.inputValues[i], 0, values, valueAt, valueCounts[i]);
        valueAt += valueCounts[i];
      }
      outputCodes = new int[call.outputTypes.length];
      for (int k = 0; k < outputCodes.length; k++)
        outputCodes[k] = hasNativeTypeCode(call.outputTypes[k]) ? call.outputTypes[k].toInt() : -1;
    }
  }

  /** {@link #laneCoverageOfCall}'s answer: the census cell of one call on one lane. */
  @Getter
  public static final class LaneCallCoverage {
    /** The cell's verdict, as the census spells it (CENTRAL_TYPED_ADMISSION, SUPPLY, DECLINE, ...). */
    private final String verdict;
    /** The cell's cause token; empty when the cell carries none. */
    private final String cause;
    /** The cell's reason; empty when the cell carries none. */
    private final String reason;
    /** Why native refuses the call (the cell is then DECLINE NATIVE_REFUSES_CALL); null when native accepts it. */
    private final String nativeReason;

    LaneCallCoverage(String verdict, String cause, String reason, String nativeReason) {
      this.verdict = verdict;
      this.cause = cause;
      this.reason = reason;
      this.nativeReason = nativeReason;
    }
  }

  /**
   * The census's own cell for {@code call} on lane {@code engine} ({@code NativeOps#kernelSpecLaneCallCoverage},
   * native {@code laneCoverageOfCall}): the verdict the census would book for that very call -- its per-role operand
   * types, call form and extents -- through the walk every census cell takes, never the row's representative sample's.
   * The one census predicate, asked of the call a graph makes. Nothing is cached or reported.
   *
   * @param engine the lane's census engine token (e.g. {@code onednn_graph}, {@code openvino})
   * @throws IllegalArgumentException when opNameOrAlias has no contract
   * @throws IllegalStateException when native cannot describe the call as itself, or names no such lane
   */
  public static LaneCallCoverage laneCoverageOfCall(String engine, String opNameOrAlias, RowCall call) {
    KernelSpecContract c = contract(opNameOrAlias);
    if (c == null)
      throw new IllegalArgumentException("No KernelSpec contract registered for op '" + opNameOrAlias + "'");
    FlatCall f = new FlatCall(call);
    String answer = Nd4j.getNativeOps().kernelSpecLaneCallCoverage(engine, c.name, f.typeCodes, f.shapes, f.ranks,
        f.values, f.valueCounts, f.typeCodes.length, call.tArgs, call.tArgs.length, call.iArgs, call.iArgs.length,
        f.outputCodes, f.outputCodes.length);
    if (answer != null && answer.startsWith("CELL ")) {
      String[] fields = answer.substring(5).split(" ", 3);
      String cause = fields.length > 1 && !"-".equals(fields[1]) ? fields[1] : "";
      return new LaneCallCoverage(fields[0], cause, fields.length > 2 ? fields[2] : "", null);
    }
    if (answer != null && answer.startsWith("NATIVE ")) {
      String why = answer.substring(7);
      return new LaneCallCoverage("DECLINE", "NATIVE_REFUSES_CALL", why, why);
    }
    throw new IllegalStateException("Native cannot answer lane " + engine + "'s census cell for a call of '" + c.name
        + "': " + (answer == null ? "no answer" : answer.startsWith("-1 ") ? answer.substring(3) : answer));
  }

  /**
   * The census cell whose verdict is a lane's on one call of opNameOrAlias's row: the cell of that very call, never
   * another call's (ADR-0194 section 6e). The one resolver a caller asks instead of naming a census row token:
   * <ul>
   *   <li>a row that declares several RowGraphs: the cell of the graph the dispatcher selects for {@code call}
   *       ({@link #selectedRowGraph});</li>
   *   <li>every other row: the census sample whose operand count is the call's -- the row's own (its name), or an
   *       alternative sample set ({@code "<row>@alt<i>"}) that states a longer call, e.g. a convolution with its bias.
   *       Two samples of that count are told apart by {@code inputShapes}: the sample equal to the call's shapes,
   *       else the samples whose operand ranks match, the row's own first (an alternative extent set of the row's own
   *       arity is another extent domain, which a caller asks by its token).</li>
   * </ul>
   *
   * @param inputShapes one entry per real input of the call, in call order; an entry is null when the caller does
   *     not know that operand's shape
   * @param call the full call; asked only for a row that declares several RowGraphs
   * @throws IllegalArgumentException when opNameOrAlias has no contract, or no census sample of the row has the
   *     call's operand count (or several do and the call's shapes do not tell them apart): the census never judged
   *     that call, and its verdict is never read off another call's cell
   */
  public static RowGraphSelection censusCellOfCall(String opNameOrAlias, long[][] inputShapes, Supplier<RowCall> call) {
    KernelSpecContract c = contract(opNameOrAlias);
    if (c == null)
      throw new IllegalArgumentException("No KernelSpec contract registered for op '" + opNameOrAlias + "'");
    if (c.rowGraphs > 1) return selectedRowGraph(c.name, call.get());
    int arity = inputShapes.length;
    List<String> tokens = new ArrayList<>();
    List<List<long[]>> samples = new ArrayList<>();
    boolean ownArity = c.variadic != null ? arity >= c.variadic.getMinInputs() : arity == c.numInputs;
    if (ownArity) {
      tokens.add(c.name);
      samples.add(c.variadic != null ? Collections.<long[]>emptyList() : c.sampleInputShapes);
    }
    List<Integer> alternativeArities = new ArrayList<>();
    for (int a = 0; a < c.alternativeSampleInputShapes.size(); a++) {
      List<long[]> set = c.alternativeSampleInputShapes.get(a);
      alternativeArities.add(set.size());
      if (set.size() != arity) continue;
      tokens.add(c.name + "@alt" + a);
      samples.add(set);
    }
    if (tokens.isEmpty())
      throw new IllegalArgumentException("The coverage census samples row '" + c.name + "' at "
          + (c.variadic != null ? ">= " + c.variadic.getMinInputs() : String.valueOf(c.numInputs)) + " operand(s)"
          + (alternativeArities.isEmpty() ? "" : ", its alternative sets at " + alternativeArities)
          + ", never at the call's " + arity + ": declare that call as an alternative sample set (ADR-0194 section 6e)");
    if (tokens.size() == 1) return new RowGraphSelection(tokens.get(0), null);
    for (int t = 0; t < tokens.size(); t++)
      if (sampleMatchesCall(samples.get(t), inputShapes, true)) return new RowGraphSelection(tokens.get(t), null);
    List<String> ranked = new ArrayList<>();
    for (int t = 0; t < tokens.size(); t++)
      if (sampleMatchesCall(samples.get(t), inputShapes, false)) ranked.add(tokens.get(t));
    if (ranked.contains(c.name)) return new RowGraphSelection(c.name, null);
    if (ranked.size() == 1) return new RowGraphSelection(ranked.get(0), null);
    throw new IllegalArgumentException("The call of row '" + c.name + "' with operand shapes "
        + Arrays.deepToString(inputShapes) + " has the operand count of census samples " + tokens + ", and its shapes "
        + (ranked.isEmpty() ? "match none of them" : "do not tell " + ranked + " apart"));
  }

  /**
   * Whether {@code sample} (one shape per operand; empty for a row that declares none) can be {@code call}'s: every
   * known call shape has the sample's rank and, when {@code exact}, equals it. An unknown shape is never exact.
   */
  private static boolean sampleMatchesCall(List<long[]> sample, long[][] call, boolean exact) {
    if (sample.isEmpty()) return !exact;
    for (int i = 0; i < call.length && i < sample.size(); i++) {
      if (call[i] == null) {
        if (exact) return false;
        continue;
      }
      if (call[i].length != sample.get(i).length || (exact && !Arrays.equals(call[i], sample.get(i)))) return false;
    }
    return true;
  }

  /** @return every cell the live coverage census carries, across every engine/row/dtype. */
  public static Collection<CoverageCell> allCoverageCells() {
    return coverageRegistry().cells.values();
  }

  /**
   * ADR-0202 Decision 6: installs {@code censusJson} as this JVM's whole census, the one {@link #allCoverageCells()},
   * {@link #coverage} and {@link #admits} read, so this JVM does not sweep it again. {@code censusJson} must be
   * {@code NativeOps#kernelSpecCoverageCensusReport}'s document (equally {@code kernelSpecLaneCoverageCensusReport("",
   * "")}'s), rendered against the same jars and native libraries: the batch-shared catalog report's reader checks that
   * before it calls this, and that it was rendered under this JVM's current coverage-sweep state. It is filed in that
   * state only: after a change of routing, helpers, numerics or device profiles the reads answer that state's census
   * instead, and restoring the state reads this one again. Only before that state's whole census is loaded: a census
   * already loaded in it, natively or by an earlier install, is never replaced, since a caller may already have read
   * its cells.
   *
   * @throws IllegalStateException when the document is not a census, reports a native failure, or the current state
   *     already holds a whole census
   */
  public static void installCoverageCensus(String censusJson) {
    if (censusJson == null || censusJson.isEmpty())
      throw new IllegalStateException("no coverage census document to install");
    CoverageCensus parsed = parseCoverage(censusJson);
    CoverageState state = coverageState();
    synchronized (state) {
      if (state.whole != null)
        throw new IllegalStateException("this JVM already loaded the whole coverage census of its current coverage-sweep "
            + "state; a census is installed only before that state's first allCoverageCells()/coverage()/admits() "
            + "read, never over one");
      state.whole = parsed;
      state.wholeInstalled = true;
    }
  }

  /**
   * ADR-0202 Decision 6: whether the current coverage-sweep state's whole census is one {@link #installCoverageCensus}
   * installed (a batch-shared census), so {@link #allCoverageCells()}, {@link #coverage} and
   * {@link #laneCoverageCells} answer from it. False in every other state: a census installed under one state never
   * answers another, whose reads ask native.
   */
  public static boolean wholeCensusInstalled() {
    CoverageState state = coverageState();
    return state.whole != null && state.wholeInstalled;
  }

  /**
   * ADR-0202: every census cell of the registered lane {@code engine}. When this coverage-sweep state's whole census is
   * already loaded ({@link #allCoverageCells()}) or installed ({@link #installCoverageCensus}), its cells of
   * {@code engine}: the lane's own census is those same cells (one per-cell admission and cell cache;
   * ScopedCoverageReportWitnessTest#laneCellsEqualTheWholeCensusSubset witnesses it), so asking native would sweep the
   * lane again for nothing. Otherwise {@link #scopedLaneCoverageCells}: only that lane is asked. It never loads the
   * whole census itself, so asking one lane never sweeps another (ADR-0202). An engine the whole census has no cell of
   * is asked of native, which refuses a name that is not a registered lane.
   *
   * @throws IllegalArgumentException when no engine is named
   * @throws IllegalStateException when native refuses the selection (a name that is not a registered lane)
   */
  public static Collection<CoverageCell> laneCoverageCells(String engine) {
    String lane = requireName(engine, "engine");
    CoverageCensus whole = coverageState().whole;
    if (whole != null) {
      List<CoverageCell> cells = new ArrayList<>();
      for (CoverageCell cell : whole.cells.values())
        if (lane.equals(cell.getEngine())) cells.add(cell);
      if (!cells.isEmpty()) return Collections.unmodifiableList(cells);
    }
    return scopedLaneCoverageCells(lane);
  }

  /**
   * ADR-0202: every census cell of the registered lane {@code engine}, always from native's
   * {@code kernelSpecLaneCoverageCensusReport(engine, "")}: only that lane is asked, through the same per-cell
   * admission and cell cache as {@link #allCoverageCells()}, so the cells equal that census's cells of {@code engine}.
   * Asked of native once per engine per coverage-sweep state, whether or not the whole census is loaded: the form a
   * witness of that equality compares with the whole census.
   *
   * @throws IllegalArgumentException when no engine is named
   * @throws IllegalStateException when native refuses the selection (a name that is not a registered lane)
   */
  public static Collection<CoverageCell> scopedLaneCoverageCells(String engine) {
    String lane = requireName(engine, "engine");
    CoverageState state = coverageState();
    return state.lanes.computeIfAbsent(lane, key -> computedIn(state,
        () -> parseCoverage(Nd4j.getNativeOps().kernelSpecLaneCoverageCensusReport(key, "")))).cells.values();
  }

  /**
   * ADR-0202: the census cells of the named registered rows on the registered lane {@code engine}, with those rows'
   * swept alternatives' cells (row token {@code "<row>@<selector>"}), as {@code kernelSpecRowCoverageCensusReport}
   * carries them. No other lane or row is asked. No row named is {@link #laneCoverageCells(String)}. Asked of native
   * once per (engine, row set) per coverage-sweep state.
   *
   * @throws IllegalArgumentException when no engine is named
   * @throws IllegalStateException when native refuses the selection (an unknown lane, an unregistered row or an alias)
   */
  public static Collection<CoverageCell> laneRowCoverageCells(String engine, String... rows) {
    String lane = requireName(engine, "engine");
    String selection = sortedNames(rows);
    if (selection.isEmpty()) return laneCoverageCells(lane);
    CoverageState state = coverageState();
    return state.laneRows.computeIfAbsent(lane + '|' + selection, key -> computedIn(state,
        () -> parseCoverage(Nd4j.getNativeOps().kernelSpecLaneCoverageCensusReport(lane, selection)))).cells.values();
  }

  /**
   * ADR-0202: {@code NativeOps#kernelSpecCatalogReport}'s {@code COVERAGE_LANE_TOTALS},
   * {@code COVERAGE_RUNTIME_AGREEMENT} and {@code COVERAGE_RUNTIME_DISAGREEMENT} lines of the named registered lanes
   * (none named: every lane), byte-identical to the full report's, from only those lanes' identity cells. Cached per
   * lane set and coverage-sweep state: the text is the process's state at the first ask in that state, its witnessed
   * column included.
   *
   * @throws IllegalStateException when native refuses the selection (an unknown lane) or fails
   */
  public static String runtimeAgreementReport(String... engines) {
    String selection = sortedNames(engines);
    CoverageState state = coverageState();
    return state.runtimeAgreement.computeIfAbsent(selection, key -> computedIn(state,
        () -> checkedReport(Nd4j.getNativeOps().kernelSpecRuntimeAgreementReport(key), RUNTIME_AGREEMENT_ERROR,
            "kernelSpecRuntimeAgreementReport")));
  }

  /**
   * ADR-0202: one section of {@code NativeOps#kernelSpecCatalogReport} alone, byte-identical to that section's text in
   * the full report ({@code NativeOps#kernelSpecCatalogSectionReport}). A failure of the section itself is its own
   * error line, as in the full report. Cached per section and coverage-sweep state.
   *
   * @throws IllegalArgumentException when no section is named
   * @throws IllegalStateException when {@code section} is not a catalog section, or the preparation failed
   */
  public static String catalogSectionReport(String section) {
    String name = requireName(section, "section");
    CoverageState state = coverageState();
    return state.catalogSections.computeIfAbsent(name, key -> computedIn(state,
        () -> checkedReport(Nd4j.getNativeOps().kernelSpecCatalogSectionReport(key), CATALOG_SECTION_ERROR,
            "kernelSpecCatalogSectionReport")));
  }

  /**
   * ADR-0202: {@code NativeOps#kernelSpecCatalogReport}'s {@code COVERAGE_OBSERVED} lines alone, with no sweep. Never
   * cached: production evidence grows with every compiled or executed program.
   *
   * @throws IllegalStateException when native fails
   */
  public static String observedCoverageReport() {
    return checkedReport(Nd4j.getNativeOps().kernelSpecObservedCoverageReport(), OBSERVED_COVERAGE_ERROR,
        "kernelSpecObservedCoverageReport");
  }

  /** {@code name} trimmed; throws when it names nothing. */
  private static String requireName(String name, String what) {
    if (name == null || name.trim().isEmpty()) throw new IllegalArgumentException("no " + what + " is named");
    return name.trim();
  }

  /** The names in {@code names} (each may itself be comma-separated), trimmed, sorted, deduplicated, comma-joined. */
  private static String sortedNames(String... names) {
    Set<String> sorted = new TreeSet<>();
    if (names != null) {
      for (String name : names) {
        if (name == null) continue;
        for (String part : name.split(",")) {
          String trimmed = part.trim();
          if (!trimmed.isEmpty()) sorted.add(trimmed);
        }
      }
    }
    return String.join(",", sorted);
  }

  /** {@code report}, or an {@link IllegalStateException} when native answered its one error line. */
  private static String checkedReport(String report, String errorPrefix, String entry) {
    if (report == null) throw new IllegalStateException("The native " + entry + " returned no report");
    if (report.startsWith(errorPrefix))
      throw new IllegalStateException("The native " + entry + " failed: " + report.trim());
    return report;
  }

  /** {@code target} null for a cell of a row that is not keyed by output type. */
  private static String coverageKey(String engine, String row, DataType dtype, DataType target) {
    return engine + ' ' + row + ' ' + dtype.toInt() + (target == null ? "" : ">" + target.toInt());
  }

  /** {@link DataType#toInt} throws for the two values libnd4j's DataType.h gives no code. */
  private static boolean hasNativeTypeCode(DataType dtype) {
    return dtype != null && dtype != DataType.COMPRESSED && dtype != DataType.UNKNOWN;
  }

  private static CoverageCensus coverageRegistry() {
    CoverageState state = coverageState();
    CoverageCensus local = state.whole;
    if (local != null) return local;
    synchronized (state) {
      if (state.whole == null)
        state.whole = computedIn(state, () -> parseCoverage(Nd4j.getNativeOps().kernelSpecCoverageCensusReport()));
      return state.whole;
    }
  }

  private static CoverageCensus parseCoverage(String json) {
    Map<String, CoverageCell> out = new LinkedHashMap<>();
    Set<String> keyedRows = new TreeSet<>();
    Set<String> untargetedKeyedRows = new TreeSet<>();
    Set<String> alternatives = new TreeSet<>();
    JsonNode root;
    try {
      root = JsonMappers.getMapper().readTree(json);
    } catch (Exception e) {
      throw new IllegalStateException("Failed to parse the native KernelSpec coverage census report", e);
    }
    // Native answers a census it could not compute with no cells and the reason. Read as a
    // census, that is "no lane has a cell for anything".
    JsonNode error = root.get("error");
    if (error != null)
      throw new IllegalStateException("The native KernelSpec coverage census failed: " + error.asText());
    // A row report's "alternatives" holds its swept alternatives' cells, keyed by their census row token
    // "<row>@<selector>" exactly as a row's cells are keyed by its name.
    for (String array : new String[] {"coverage", "alternatives"}) {
      JsonNode cells = root.get(array);
      if (cells == null) continue;
      for (JsonNode cellNode : cells) {
        CoverageCell cell = parseCoverageCell(cellNode);
        out.put(coverageKey(cell.getEngine(), cell.getRow(), cell.getDtype(), cell.getTargetDtype()), cell);
        if (cell.getTargetDtype() != null) keyedRows.add(cell.getRow());
        // A keyed cell whose call passes no output-type argument (a free-dArg row's default call) is also the
        // dtype's own cell: a caller that names no output type makes that call.
        JsonNode untargeted = cellNode.get("untargetedCall");
        if (cell.getTargetDtype() != null && untargeted != null && untargeted.asBoolean()) {
          out.put(coverageKey(cell.getEngine(), cell.getRow(), cell.getDtype(), null), cell);
          untargetedKeyedRows.add(cell.getRow());
        }
        if ("alternatives".equals(array)) alternatives.add(cell.getRow());
      }
    }
    return new CoverageCensus(Collections.unmodifiableMap(out), Collections.unmodifiableSet(keyedRows),
        Collections.unmodifiableSet(untargetedKeyedRows), Collections.unmodifiableSet(alternatives));
  }

  private static CoverageCell parseCoverageCell(JsonNode node) {
    JsonNode target = node.get("targetDtype");
    return new CoverageCell(
        node.get("engine").asText(),
        node.get("row").asText(),
        dataTypeOf(node.get("dtype")),
        target == null || target.isNull() ? null : dataTypeOf(target),
        node.get("key").asText(),
        node.get("verdict").asText(),
        node.get("cause").asText(),
        node.get("detail").asText());
  }

  /**
   * One (engine, row, dtype) admission cell from the live coverage census ({@link #coverage}).
   * {@code verdict} is one of {@code CENTRAL_TYPED_ADMISSION}/{@code SUPPLY}/{@code DECLINE}/
   * {@code NATIVE_DEFERRED}/{@code DEVICE_BUILD_UNVERIFIED}; {@code cause} is {@code ""} for
   * {@code CENTRAL_TYPED_ADMISSION} and otherwise a single stable cause token; {@code detail} is
   * the free-form explanation populated for {@code DECLINE}/{@code NATIVE_DEFERRED}/
   * {@code DEVICE_BUILD_UNVERIFIED} only. {@code targetDtype} is the type output 0 is written at for a
   * row whose output type is a call argument (cast, bitcast, ggml_dequantize), {@code null} for every
   * other row; {@code key} is the cell's census token ({@code F32}, or {@code F32>I64} for a keyed row),
   * the one the COVERAGE lines and the execution ledger name the cell by.
   */
  @Getter
  public static final class CoverageCell {
    private final String engine;
    private final String row;
    private final DataType dtype;
    private final DataType targetDtype;
    private final String key;
    private final String verdict;
    private final String cause;
    private final String detail;

    CoverageCell(String engine, String row, DataType dtype, DataType targetDtype, String key, String verdict,
        String cause, String detail) {
      this.engine = engine;
      this.row = row;
      this.dtype = dtype;
      this.targetDtype = targetDtype;
      this.key = key;
      this.verdict = verdict;
      this.cause = cause;
      this.detail = detail;
    }
  }

  // ---- JSON parsing (NativeOps#kernelSpecContractReport's schema) -----------------------

  private static Map<String, KernelSpecContract> parseAll(String json) {
    Map<String, KernelSpecContract> out = new LinkedHashMap<>();
    JsonNode root;
    try {
      root = JsonMappers.getMapper().readTree(json);
    } catch (Exception e) {
      throw new IllegalStateException("Failed to parse the native KernelSpec contract report", e);
    }
    JsonNode ops = root.get("ops");
    if (ops == null) return Collections.unmodifiableMap(out);
    for (JsonNode opNode : ops) {
      KernelSpecContract contract = parseOp(opNode);
      out.put(contract.name, contract);
      for (String alias : contract.aliases) out.putIfAbsent(alias, contract);
    }
    return Collections.unmodifiableMap(out);
  }

  private static KernelSpecContract parseOp(JsonNode node) {
    List<String> aliases = new ArrayList<>();
    for (JsonNode a : node.get("aliases")) aliases.add(a.asText());
    List<OpSignature> signatures = new ArrayList<>();
    for (JsonNode s : node.get("signatures")) signatures.add(parseSignature(s));
    List<ScalarParam> scalars = new ArrayList<>();
    for (JsonNode s : node.get("scalars")) scalars.add(parseScalarParam(s));
    List<IArgParam> iArgs = new ArrayList<>();
    for (JsonNode s : node.get("iArgs")) iArgs.add(parseIArgParam(s));
    List<LiteralIntInput> literalIntInputs = new ArrayList<>();
    for (JsonNode s : node.get("literalIntInputs")) literalIntInputs.add(parseLiteralIntInput(s));
    List<OutputSpec> outputs = new ArrayList<>();
    for (JsonNode s : node.get("outputs"))
      outputs.add(new OutputSpec(s.get("likeInput").asInt(), s.get("sumsBroadcastAxes").asBoolean()));
    List<String> alignments = new ArrayList<>();
    for (JsonNode a : node.get("alignments")) alignments.add(a.asText());
    List<List<long[]>> alternativeSets = new ArrayList<>();
    for (JsonNode set : node.get("alternativeSampleInputShapes")) alternativeSets.add(parseShapeList(set));
    return new KernelSpecContract(
        node.get("name").asText(),
        aliases,
        node.get("identity").asText(),
        node.get("category").asText(),
        node.get("descriptorHash").asLong(),
        node.get("legacyFamily").asInt(),
        node.get("legacyOpNum").asInt(),
        node.get("numInputs").asInt(),
        node.get("hasBody").asBoolean(),
        signatures,
        scalars,
        iArgs,
        literalIntInputs,
        parseDtypeSet(node.get("dtypes")),
        node.get("numOutputs").asInt(),
        node.get("outputCountIsRuntime").asBoolean(),
        outputs,
        alignments,
        node.get("indexSpaceInput").asInt(),
        parseReduceArgs(node.get("reduceArgs")),
        parseVariadic(node.get("variadic")),
        parseShapeList(node.get("sampleInputShapes")),
        alternativeSets,
        node.get("rowGraphs").asInt(),
        parseOutputTypeArgument(node.get("outputTypeArgument")));
  }

  private static OutputTypeArgument parseOutputTypeArgument(JsonNode node) {
    if (node == null || node.isNull()) return null;
    JsonNode codesNode = node.get("codes");
    Map<Long, DataType> codes = null;
    if (codesNode != null && !codesNode.isNull()) {
      codes = new LinkedHashMap<>();
      for (JsonNode c : codesNode) codes.put(c.get("code").asLong(), dataTypeOf(c.get("type")));
    }
    return new OutputTypeArgument(node.get("name").asText(), node.get("iArgIndex").asInt(), codes);
  }

  /** One shape per operand, as the contract report lists a census sample. */
  private static List<long[]> parseShapeList(JsonNode node) {
    List<long[]> shapes = new ArrayList<>();
    for (JsonNode shape : node) {
      long[] dims = new long[shape.size()];
      for (int d = 0; d < dims.length; d++) dims[d] = shape.get(d).asLong();
      shapes.add(dims);
    }
    return shapes;
  }

  private static ReduceArgs parseReduceArgs(JsonNode node) {
    if (node == null || node.isNull()) return null;
    List<String> outputRows = new ArrayList<>();
    for (JsonNode r : node.get("outputRows")) outputRows.add(r.asText());
    return new ReduceArgs(
        node.get("axes").asText(),
        node.get("keepDims").asText(),
        node.get("emptyAxesIsIdentity").asBoolean(),
        node.get("biasCorrectedArg").asBoolean(),
        node.get("expansion").asText(),
        outputRows);
  }

  private static VariadicSpec parseVariadic(JsonNode node) {
    if (node == null || node.isNull()) return null;
    List<VariadicSignature> signatures = new ArrayList<>();
    for (JsonNode s : node.get("signatures"))
      signatures.add(
          new VariadicSignature(s.get("family").asInt(), s.get("arity").asInt(), parseSignature(s.get("signature"))));
    return new VariadicSpec(node.get("minInputs").asInt(), signatures);
  }

  private static OpSignature parseSignature(JsonNode node) {
    List<Set<DataType>> inputs = new ArrayList<>();
    for (JsonNode in : node.get("inputs")) inputs.add(parseDtypeSet(in));
    return new OpSignature(
        inputs,
        node.get("sameInputTypes").asBoolean(),
        parseDtypeSet(node.get("output")),
        node.get("outputRule").asText(),
        node.get("compute").asText(),
        node.get("independentOutputType").asBoolean(),
        node.get("bodyDescribes").asBoolean(),
        parseIntSet(node.get("predicateInputs")),
        parseIntSet(node.get("indexInputs")),
        node.get("note").asText());
  }

  private static ScalarParam parseScalarParam(JsonNode node) {
    JsonNode defaultValue = node.get("defaultValue");
    return new ScalarParam(
        node.get("name").asText(),
        node.get("tArgIndex").asInt(),
        defaultValue.isTextual() ? parseSpecialDouble(defaultValue.asText()) : defaultValue.asDouble(),
        node.get("required").asBoolean(),
        node.get("exactCompare").asBoolean(),
        node.get("lengthRatioNumeratorInput").asInt(),
        node.get("lengthRatioDenominatorInput").asInt(),
        node.get("boundGroupSize").asInt());
  }

  private static IArgParam parseIArgParam(JsonNode node) {
    return new IArgParam(
        node.get("name").asText(),
        node.get("iArgIndex").asInt(),
        node.get("defaultValue").asLong(),
        node.get("isLayoutArg").asBoolean());
  }

  private static LiteralIntInput parseLiteralIntInput(JsonNode node) {
    return new LiteralIntInput(
        node.get("operandIndex").asInt(),
        parseLongList(node.get("values")),
        dataTypeOf(node.get("dtype")),
        parseLongList(node.get("shape")),
        node.get("atProbeDType").asBoolean());
  }

  private static DataType dataTypeOf(JsonNode dtypeNode) {
    return DataType.fromInt(dtypeNode.get("code").asInt());
  }

  private static Set<DataType> parseDtypeSet(JsonNode arrayNode) {
    Set<DataType> out = EnumSet.noneOf(DataType.class);
    for (JsonNode dtypeNode : arrayNode) out.add(dataTypeOf(dtypeNode));
    return out;
  }

  private static Set<Integer> parseIntSet(JsonNode arrayNode) {
    Set<Integer> out = new TreeSet<>();
    for (JsonNode n : arrayNode) out.add(n.asInt());
    return out;
  }

  private static List<Long> parseLongList(JsonNode arrayNode) {
    List<Long> out = new ArrayList<>();
    for (JsonNode n : arrayNode) out.add(n.asLong());
    return Collections.unmodifiableList(out);
  }

  private static double parseSpecialDouble(String text) {
    switch (text) {
      case "NaN":
        return Double.NaN;
      case "Infinity":
        return Double.POSITIVE_INFINITY;
      case "-Infinity":
        return Double.NEGATIVE_INFINITY;
      default:
        return Double.parseDouble(text);
    }
  }

  // ---- output / reduction / variadic value classes ---------------------------------------

  /** One output of a multi-output body (libnd4j {@code KernelOutputSpec}). */
  @Getter
  public static final class OutputSpec {
    /** The input whose shape and storage type this output takes. */
    private final int likeInput;
    /** True when the output sums its per-element values over the axes {@code likeInput} broadcasts. */
    private final boolean sumsBroadcastAxes;

    OutputSpec(int likeInput, boolean sumsBroadcastAxes) {
      this.likeInput = likeInput;
      this.sumsBroadcastAxes = sumsBroadcastAxes;
    }
  }

  /** A REDUCTION row's argument convention (libnd4j {@code ReduceArgSpec}) and member rows. */
  @Getter
  public static final class ReduceArgs {
    /** How the axes are read: {@code INPUT_THEN_IARGS}, {@code IARGS_THEN_INPUT}, {@code LAST_AXIS}, {@code ALL_AXES}. */
    private final String axes;
    /** How keepDims is read: {@code BARG_THEN_TARG}, {@code TARG}, {@code BARG}, {@code IARG_DEFAULT_TRUE}. */
    private final String keepDims;
    private final boolean emptyAxesIsIdentity;
    private final boolean biasCorrectedArg;
    /** The shared multi-pass expansion ({@code NONE} for a plain triple). */
    private final String expansion;
    /** The member REDUCTION rows producing each output of a multi-output reduction, else empty. */
    private final List<String> outputRows;

    ReduceArgs(
        String axes,
        String keepDims,
        boolean emptyAxesIsIdentity,
        boolean biasCorrectedArg,
        String expansion,
        List<String> outputRows) {
      this.axes = axes;
      this.keepDims = keepDims;
      this.emptyAxesIsIdentity = emptyAxesIsIdentity;
      this.biasCorrectedArg = biasCorrectedArg;
      this.expansion = expansion;
      this.outputRows = Collections.unmodifiableList(outputRows);
    }
  }

  /**
   * A variadic fold row's types: the minimum arity and each declared signature family rendered at
   * the minimum arity and one past it.
   */
  @Getter
  public static final class VariadicSpec {
    private final int minInputs;
    private final List<VariadicSignature> signatures;

    VariadicSpec(int minInputs, List<VariadicSignature> signatures) {
      this.minInputs = minInputs;
      this.signatures = Collections.unmodifiableList(signatures);
    }
  }

  /** One variadic signature family rendered at one arity. */
  @Getter
  public static final class VariadicSignature {
    private final int family;
    private final int arity;
    private final OpSignature signature;

    VariadicSignature(int family, int arity, OpSignature signature) {
      this.family = family;
      this.arity = arity;
      this.signature = signature;
    }
  }

  // ---- parameter value classes -----------------------------------------------------------

  /** A tArgs-backed scalar parameter (libnd4j {@code ScalarParamSpec}). */
  @Getter
  public static final class ScalarParam {
    private final String name;
    private final int tArgIndex;
    private final double defaultValue;
    private final boolean required;
    private final boolean exactCompare;
    private final int lengthRatioNumeratorInput;
    private final int lengthRatioDenominatorInput;
    private final int boundGroupSize;

    ScalarParam(
        String name,
        int tArgIndex,
        double defaultValue,
        boolean required,
        boolean exactCompare,
        int lengthRatioNumeratorInput,
        int lengthRatioDenominatorInput,
        int boundGroupSize) {
      this.name = name;
      this.tArgIndex = tArgIndex;
      this.defaultValue = defaultValue;
      this.required = required;
      this.exactCompare = exactCompare;
      this.lengthRatioNumeratorInput = lengthRatioNumeratorInput;
      this.lengthRatioDenominatorInput = lengthRatioDenominatorInput;
      this.boundGroupSize = boundGroupSize;
    }
  }

  /**
   * The integer argument whose value names a row's output 0 type (libnd4j {@code nativeCoverageOutputTypeArgument}):
   * cast's and bitcast's target type, ggml_dequantize's outputDtype.
   */
  @Getter
  public static final class OutputTypeArgument {
    private final String name;
    /** Its position in the call's IArgs. */
    private final int iArgIndex;
    /**
     * Its own type codec, code to type, or {@code null} when its value is a DataType code ({@link DataType#toInt()}).
     */
    private final Map<Long, DataType> codes;

    OutputTypeArgument(String name, int iArgIndex, Map<Long, DataType> codes) {
      this.name = name;
      this.iArgIndex = iArgIndex;
      this.codes = codes == null ? null : Collections.unmodifiableMap(codes);
    }

    /**
     * @return the type output 0 is written at when this argument has {@code value}
     * @throws IllegalArgumentException when {@code value} names no type
     */
    public DataType typeOf(long value) {
      if (codes != null) {
        DataType type = codes.get(value);
        if (type == null)
          throw new IllegalArgumentException("Output-type argument '" + name + "' (iArg " + iArgIndex + ") value "
              + value + " is no code of its type codec " + codes);
        return type;
      }
      DataType type = null;
      if (value >= 0 && value <= Integer.MAX_VALUE) {
        try {
          type = DataType.fromInt((int) value);
        } catch (UnsupportedOperationException e) {
          type = null;
        }
      }
      if (type == null || type == DataType.UNKNOWN)
        throw new IllegalArgumentException("Output-type argument '" + name + "' (iArg " + iArgIndex + ") value "
            + value + " is no DataType code");
      return type;
    }
  }

  /** An iArgs-backed structural parameter (libnd4j {@code IArgParamSpec}). */
  @Getter
  public static final class IArgParam {
    private final String name;
    private final int iArgIndex;
    private final long defaultValue;
    private final boolean isLayoutArg;

    IArgParam(String name, int iArgIndex, long defaultValue, boolean isLayoutArg) {
      this.name = name;
      this.iArgIndex = iArgIndex;
      this.defaultValue = defaultValue;
      this.isLayoutArg = isLayoutArg;
    }
  }

  /** A row's own fixed-content literal integer-vector operand (libnd4j {@code LiteralIntInputSpec}). */
  @Getter
  public static final class LiteralIntInput {
    private final int operandIndex;
    private final List<Long> values;
    private final DataType dtype;
    private final List<Long> shape;
    private final boolean atProbeDType;

    LiteralIntInput(int operandIndex, List<Long> values, DataType dtype, List<Long> shape, boolean atProbeDType) {
      this.operandIndex = operandIndex;
      this.values = values;
      this.dtype = dtype;
      this.shape = shape;
      this.atProbeDType = atProbeDType;
    }
  }
}
