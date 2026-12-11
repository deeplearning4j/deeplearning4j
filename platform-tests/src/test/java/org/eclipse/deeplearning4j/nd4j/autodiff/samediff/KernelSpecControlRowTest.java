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
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.contract.KernelSpecContract;
import org.nd4j.linalg.factory.Nd4j;

/**
 * {@code autoregressive_decode} is the one native op that is control flow rather than a kernel: the host drives a
 * data-dependent number of replays of the decoder plan the op is handed, samples a token between replays and stops on
 * an end-of-sequence token, a stop sequence or {@code maxNewTokens} ({@code OP_TRAIT_NATIVE_HOST_LOOP},
 * {@code NativeSlot::requiresLiveHostExecution}). The census used to carry it as a native identity with no row
 * ({@code NO_ROW}). ADR-0169 decision 2 gives such an op a body-less CONTROL row, which states only the op's identity;
 * the ops of the decoder body are ordinary plan slots with rows and lane verdicts of their own, which is what a lane
 * covers of a decode.
 *
 * <p>So every lane's verdict for the row is {@code NATIVE_DEFERRED} (KernelLaneCoverage.cpp
 * {@code centralLaneCoverage}): the lane neither lowers nor declines it, the plan runs it. The cell names its row
 * ({@code NATIVE_DEFERRED:autoregressive_decode}) and its detail is the census line that says why. The row has no
 * central program, which the registry prints as {@code form=NONE}.
 */
@Tag(TagNames.SAMEDIFF)
public class KernelSpecControlRowTest {

  private static final String ROW = "autoregressive_decode";
  private static final String IDENTITY = "declarable/" + ROW;
  private static final String CAUSE = "NATIVE_DEFERRED:" + ROW;
  private static final String DEFERRED = "NATIVE_DEFERRED";
  private static final String NOT_IN_ARTIFACT = "NOT_IN_ARTIFACT";

  private static final Pattern REGISTRY_HEADER =
      Pattern.compile("^KSREGISTRY artifact=(\\S+) rows=(\\d+) lanes=(\\S+) absentLanes=(\\S+)$");
  private static final Pattern REGISTRY_ROW = Pattern.compile("^KSROW " + ROW + " form=(BODY|RECIPE|NONE) .*$");
  private static final Pattern REGISTRY_NONE = Pattern.compile("^KSROW_NONE " + ROW + " (.+)$");
  private static final Pattern REGISTRY_LANE =
      Pattern.compile("^KSROW_LANE " + ROW + " (\\S+) (\\S+)(?: (\\S+))?(?: cause=(\\S+))?(?: detail=(.*))?$");

  /** {@code COVERAGE <engine> <row> <dtype> <verdict> [<cause> [<detail>]]}. */
  private static final Pattern COVERAGE_CELL = Pattern.compile(
      "^COVERAGE (\\S+) " + ROW + " (\\S+) "
          + "(CENTRAL_TYPED_ADMISSION|SUPPLY|DECLINE|NATIVE_DEFERRED|DEVICE_BUILD_UNVERIFIED)(?: (\\S+)(?: (.*))?)?$");
  /** {@code COVERAGE_ROW <engine> <row> <state> compiled=<n> nativeRegion=<n> dtypes=<n> mapped=<n> unknown=<n>}. */
  private static final Pattern COVERAGE_ROW = Pattern.compile(
      "^COVERAGE_ROW (\\S+) " + ROW + " (\\S+) compiled=(\\d+) nativeRegion=(\\d+) dtypes=(\\d+) mapped=(\\d+) "
          + "unknown=(\\d+)$");
  /** {@code COVERAGE_NATIVE <identity> DECLARABLE <primary> <cpu> <cuda> <dtype mask> <row>}. */
  private static final Pattern NATIVE_IDENTITY =
      Pattern.compile("^COVERAGE_NATIVE " + IDENTITY + " DECLARABLE " + ROW + " \\S+ \\S+ (\\S+) (\\S+)$");
  /** {@code COVERAGE_NATIVE_LANE <engine> <identity> <dtype> <hasRow> <admitted> <executed> <production> <verdict>
   *  <cause|-> <reason>}. */
  private static final Pattern NATIVE_LANE = Pattern.compile(
      "^COVERAGE_NATIVE_LANE (\\S+) " + IDENTITY + " (\\S+) (\\d) (\\d) (\\d) (\\d) (\\S+) (\\S+) (.*)$");

  /** The explanation a NATIVE_DEFERRED cell of a CONTROL row carries (KernelLaneCoverage.cpp nativeDeferredReason). */
  private static void assertExplainsBodyOpCoverage(String detail, String where) {
    assertNotNull(detail, where + ": no detail");
    assertFalse(detail.trim().isEmpty(), where + ": empty detail");
    assertTrue(detail.contains("CONTROL"), where + ": the detail does not name the CONTROL category: " + detail);
    assertTrue(detail.contains("body"),
        where + ": the detail does not say the op's body ops are what a lane covers: " + detail);
  }

  /**
   * The registry states the row as a CONTROL op with no central program ({@code form=NONE}, reason
   * {@code no-program}: the dispatcher's own answer for a row that declares no primitive program), and every lane this
   * artifact registers prints {@code NATIVE_DEFERRED} for it with the cause that names the row.
   */
  @Test
  @Timeout(3600)
  public void autoregressiveDecodeIsAControlRowWithNoProgramThatEveryLaneDefersToThePlan() {
    final KernelSpecContract contract = KernelSpecContract.contract(ROW);
    assertNotNull(contract, ROW + " is not a registered KernelSpec row: it is still a native identity with no row");
    assertEquals("CONTROL", contract.getCategory(), ROW + " is a control op, not a kernel");
    assertFalse(contract.isHasBody(), ROW + " is body-less: the ops of its decoder body carry the rows");

    final String report = Nd4j.getNativeOps().kernelSpecRowRegistryReport(ROW);
    assertNotNull(report, "kernelSpecRowRegistryReport returned null");
    assertFalse(report.startsWith("KSREGISTRY_ERROR"), report);

    final String[] lines = report.split("\n");
    final Matcher header = REGISTRY_HEADER.matcher(lines[0]);
    assertTrue(header.matches(), "first line is not the KSREGISTRY header: " + lines[0]);
    final Set<String> registered = new LinkedHashSet<>();
    if (!"-".equals(header.group(3))) registered.addAll(Arrays.asList(header.group(3).split(",")));
    final Set<String> absent = new LinkedHashSet<>();
    if (!"-".equals(header.group(4))) absent.addAll(Arrays.asList(header.group(4).split(",")));

    String form = null;
    String noProgramReason = null;
    final List<Matcher> laneLines = new ArrayList<>();
    for (String line : lines) {
      Matcher m;
      if ((m = REGISTRY_ROW.matcher(line)).matches()) {
        assertNull(form, "the row is printed twice");
        form = m.group(1);
      } else if ((m = REGISTRY_NONE.matcher(line)).matches()) {
        noProgramReason = m.group(1);
      } else if ((m = REGISTRY_LANE.matcher(line)).matches()) {
        laneLines.add(m);
      }
    }
    assertNotNull(form, ROW + " is not printed by the row registry: " + report);
    assertEquals("NONE", form, ROW + " has no central program: its registry form is NONE");
    assertNotNull(noProgramReason, ROW + " states no reason why it has no central program: " + report);
    assertTrue(noProgramReason.startsWith("no-program"),
        ROW + " has no program because the row declares none (no-program), not for another reason: "
            + noProgramReason);

    final Set<String> lanesWithCells = new LinkedHashSet<>();
    for (Matcher lane : laneLines) {
      final String name = lane.group(1);
      final String verdict = lane.group(2);
      if (NOT_IN_ARTIFACT.equals(verdict)) {
        assertTrue(absent.contains(name), name + " is printed NOT_IN_ARTIFACT but the header does not list it absent");
        continue;
      }
      lanesWithCells.add(name);
      final String where = name + "/" + ROW;
      assertEquals(DEFERRED, verdict, where + ": the plan runs a control op, a lane neither lowers nor declines it: "
          + lane.group(0));
      assertEquals(CAUSE, lane.group(4), where + ": the cell names its own row as the cause: " + lane.group(0));
      assertExplainsBodyOpCoverage(lane.group(5), where);
    }
    assertTrue(registered.containsAll(lanesWithCells),
        "a lane prints a cell for " + ROW + " but the header does not register it: " + lanesWithCells + " vs "
            + registered);
    assertFalse(!registered.isEmpty() && lanesWithCells.isEmpty(),
        "the artifact registers lanes " + registered + " but none prints a verdict for " + ROW + ": " + report);
  }

  /**
   * The row sweep of the one row: every cell of every registered lane is {@code NATIVE_DEFERRED} with the row-naming
   * cause and the body-op coverage explanation, never {@code NO_ROW}, and each (lane, row) group closes with a
   * {@code COVERAGE_ROW} line whose state is {@code NATIVE_DEFERRED} -- every cell deferred, none compiled.
   */
  @Test
  @Timeout(3600)
  public void everyLaneCellOfTheControlRowIsNativeDeferredAndExplainsBodyOpCoverage() {
    final String report = Nd4j.getNativeOps().kernelSpecRowSweepReport(ROW);
    assertNotNull(report, "kernelSpecRowSweepReport returned null");
    assertFalse(report.startsWith("ROW_SWEEP_ERROR"), report);

    final Map<String, Set<String>> dtypesByEngine = new LinkedHashMap<>();
    final Map<String, Matcher> rowLineByEngine = new LinkedHashMap<>();
    for (String line : report.split("\n")) {
      Matcher m;
      if ((m = COVERAGE_CELL.matcher(line)).matches()) {
        final String where = m.group(1) + "/" + ROW + "/" + m.group(2);
        assertEquals(DEFERRED, m.group(3), where + ": " + line);
        assertEquals(CAUSE, m.group(4), where + ": the cause is not the row's own name: " + line);
        assertExplainsBodyOpCoverage(m.group(5), where);
        assertTrue(dtypesByEngine.computeIfAbsent(m.group(1), k -> new LinkedHashSet<>()).add(m.group(2)),
            where + ": the cell is printed twice");
      } else if ((m = COVERAGE_ROW.matcher(line)).matches()) {
        assertNull(rowLineByEngine.put(m.group(1), m), m.group(1) + ": two COVERAGE_ROW lines for " + ROW);
      }
    }
    assertFalse(dtypesByEngine.isEmpty(), "no lane printed a COVERAGE cell for " + ROW + ": " + report);
    for (Map.Entry<String, Set<String>> engine : dtypesByEngine.entrySet()) {
      assertTrue(engine.getValue().contains("F32"),
          engine.getKey() + ": the canonical F32 cell of " + ROW + " is not swept: " + engine.getValue());
      final Matcher row = rowLineByEngine.get(engine.getKey());
      assertNotNull(row, engine.getKey() + ": no COVERAGE_ROW line closes the cells of " + ROW);
      assertEquals(DEFERRED, row.group(2), engine.getKey() + ": the row state of a control op is NATIVE_DEFERRED: "
          + row.group(0));
      assertEquals("0", row.group(3), engine.getKey() + ": a control op compiles on no lane: " + row.group(0));
      assertEquals("0", row.group(4), engine.getKey() + ": a control op is no native region: " + row.group(0));
      assertEquals(String.valueOf(engine.getValue().size()), row.group(5),
          engine.getKey() + ": COVERAGE_ROW counts the cells printed for the row: " + row.group(0));
    }
    assertEquals(dtypesByEngine.keySet(), rowLineByEngine.keySet(), "every engine with cells closes with its COVERAGE_ROW");
  }

  /**
   * The catalog census, whose denominator is the native identities: {@code declarable/autoregressive_decode} joins
   * its row (the {@code COVERAGE_NATIVE} row column is the row, not {@code -}), and every lane's identity cell is
   * {@code NATIVE_DEFERRED} -- declared, never admitted, never a production route -- with the row-naming cause and the
   * explanation, where it was a {@code NO_ROW} decline.
   */
  @Test
  @Timeout(3600)
  public void autoregressiveDecodeIsNoLongerNoRowInTheCatalogCensus() {
    // The row's own sweep carries the COVERAGE_NATIVE / COVERAGE_NATIVE_LANE lines of the identities that join it.
    final String report = Nd4j.getNativeOps().kernelSpecRowSweepReport(ROW);
    assertNotNull(report, "kernelSpecRowSweepReport returned null");
    assertFalse(report.startsWith("ROW_SWEEP_ERROR"), report);

    String identityRow = null;
    int laneCells = 0;
    for (String line : report.split("\n")) {
      Matcher m;
      if ((m = NATIVE_IDENTITY.matcher(line)).matches()) {
        assertNull(identityRow, IDENTITY + " is enumerated twice");
        identityRow = m.group(2);
      } else if ((m = NATIVE_LANE.matcher(line)).matches()) {
        laneCells++;
        final String where = m.group(1) + "/" + IDENTITY + "/" + m.group(2);
        assertEquals("1", m.group(3), where + ": the identity has no registered row (NO_ROW): " + line);
        assertEquals("0", m.group(4), where + ": a control op is never admitted by a lane: " + line);
        assertEquals("0", m.group(6), where + ": a control op is not a production route of a lane: " + line);
        assertEquals(DEFERRED, m.group(7), where + ": " + line);
        assertEquals(CAUSE, m.group(8), where + ": the cause is not the row's own name: " + line);
        assertExplainsBodyOpCoverage(m.group(9), where);
      }
    }
    assertEquals(ROW, identityRow, IDENTITY + " does not join its KernelSpec row in the COVERAGE_NATIVE line");
    assertTrue(laneCells > 0, "no lane carries a COVERAGE_NATIVE_LANE cell for " + IDENTITY);
  }

  // ---- every other body-less plan-level row (ADR-0169 decision 2) ----------------------------------------------------

  /**
   * The body-less rows ADR-0169 decision 2 adds beside {@code autoregressive_decode}: each native op that is plan
   * control flow, a list op, or a host effect states only its identity -- name, category, the arity its descriptor
   * declares -- and no program (KernelSpecRowsE.cpp). Parameters: row name, ADR-0169 category, declared input arity.
   * Each row is guarded by its own op's {@code NOT_EXCLUDED} policy, and the artifact these tests run against compiles
   * every op, so a row that is not registered is a failure (as for {@code autoregressive_decode}), never a skip.
   */
  static Stream<Arguments> planLevelRows() {
    return Stream.of(
        // CONTROL: the plan runs the op as control flow around the ops of its body (flow/flow_control_ops.cpp).
        Arguments.of("Switch", "CONTROL", 2),
        Arguments.of("While", "CONTROL", 1),
        Arguments.of("OpScope", "CONTROL", 1),
        Arguments.of("Conditional", "CONTROL", 1),
        Arguments.of("Return", "CONTROL", 1),
        // LIST: the plan runs the op on list slots (ADR-0152); the list handle is an operand (generic/list/*.cpp).
        Arguments.of("clone_list", "LIST", 1),
        Arguments.of("create_list", "LIST", 0),
        Arguments.of("delete_list", "LIST", 1),
        Arguments.of("gather_list", "LIST", 2),
        Arguments.of("pick_list", "LIST", 1),
        Arguments.of("read_list", "LIST", 1),
        Arguments.of("scatter_list", "LIST", 1),
        Arguments.of("size_list", "LIST", 1),
        Arguments.of("split_list", "LIST", 2),
        Arguments.of("stack_list", "LIST", 1),
        Arguments.of("unstack_list", "LIST", 1),
        Arguments.of("write_list", "LIST", 2),
        // HOST_EFFECT: the plan performs a host-side effect (assert, print, seed state, checkpoint copy, host RNG).
        Arguments.of("Assert", "HOST_EFFECT", 1),
        Arguments.of("checkpoint_offload_d2h", "HOST_EFFECT", 1),
        Arguments.of("checkpoint_prefetch_h2d", "HOST_EFFECT", 1),
        Arguments.of("get_seed", "HOST_EFFECT", 0),
        Arguments.of("print_affinity", "HOST_EFFECT", 1),
        Arguments.of("print_variable", "HOST_EFFECT", 1),
        Arguments.of("random_crop", "HOST_EFFECT", 2),
        Arguments.of("set_seed", "HOST_EFFECT", 1));
  }

  /**
   * The census token of a dtype a row mask can state (KernelDTypeBits.cpp {@code kernelDTypeBitNames}), the two FP8
   * storages included. A row's mask has no bit for the string dtypes (UTF8/16/32), which a native identity that takes
   * any type still gets census cells for: the census declines those with {@code ROW_DTYPE_MASK} (centralLaneCoverage)
   * -- the row still joins, it is never {@code NO_ROW} and never admitted.
   */
  private static String dtypeToken(DataType dtype) {
    switch (dtype) {
      case FLOAT:
        return "F32";
      case HALF:
        return "F16";
      case BFLOAT16:
        return "BF16";
      case DOUBLE:
        return "F64";
      case INT:
        return "I32";
      case LONG:
        return "I64";
      case BYTE:
        return "I8";
      case BOOL:
        return "BOOL";
      case SHORT:
        return "I16";
      case UBYTE:
        return "U8";
      case UINT16:
        return "U16";
      case UINT32:
        return "U32";
      case UINT64:
        return "U64";
      case FLOAT8:
        return "F8";
      case FLOAT8_E5M2:
        return "F8_E5M2";
      default:
        throw new IllegalArgumentException("a KernelSpec row mask has no bit for " + dtype);
    }
  }

  /** The explanation a NATIVE_DEFERRED cell of a body-less plan-level row carries (nativeDeferredReason). */
  private static void assertExplainsDeferral(String detail, String row, String category, String where) {
    assertNotNull(detail, where + ": no detail");
    assertTrue(detail.startsWith(row + " is "), where + ": the detail does not open with the row's own name: " + detail);
    assertTrue(detail.contains("(ADR-0169 " + category + ")"),
        where + ": the detail does not name the " + category + " category: " + detail);
    assertTrue(detail.endsWith("no kernel for the lane to lower or decline"),
        where + ": the detail does not say the op has no kernel for a lane to lower or decline: " + detail);
  }

  /** The row's contract; fails when the row is not registered, which leaves its op a native identity with no row. */
  private static KernelSpecContract requireRegistered(String row) {
    final KernelSpecContract contract = KernelSpecContract.contract(row);
    assertNotNull(contract, row + " is not a registered KernelSpec row: it is still a native identity with no row");
    return contract;
  }

  /**
   * The registry states each row as a body-less op of its ADR-0169 category with the declared arity and no central
   * program ({@code form=NONE}, reason {@code no-program}), and every lane this artifact registers prints
   * {@code NATIVE_DEFERRED} for it with the cause that names the row and the category's own explanation.
   */
  @ParameterizedTest(name = "{0}")
  @MethodSource("planLevelRows")
  @Timeout(3600)
  public void planLevelRowIsABodylessRowWithNoProgramThatEveryLaneDefersToThePlan(
      String row, String category, int numInputs) {
    final KernelSpecContract contract = requireRegistered(row);
    assertEquals(category, contract.getCategory(), row + " is a " + category + " op, not a kernel");
    assertFalse(contract.isHasBody(), row + " is body-less: a " + category + " row states only the op's identity");
    assertEquals(numInputs, contract.getNumInputs(), row + ": the row declares the arity its op's descriptor does");
    assertFalse(contract.getDtypes().isEmpty(), row + ": the row states no dtype universe");

    final String report = Nd4j.getNativeOps().kernelSpecRowRegistryReport(row);
    assertNotNull(report, "kernelSpecRowRegistryReport returned null");
    assertFalse(report.startsWith("KSREGISTRY_ERROR"), report);

    final String quoted = Pattern.quote(row);
    final Pattern registryRow = Pattern.compile("^KSROW " + quoted + " form=(BODY|RECIPE|NONE) .*$");
    final Pattern registryNone = Pattern.compile("^KSROW_NONE " + quoted + " (.+)$");
    final Pattern registryLane =
        Pattern.compile("^KSROW_LANE " + quoted + " (\\S+) (\\S+)(?: (\\S+))?(?: cause=(\\S+))?(?: detail=(.*))?$");

    final String[] lines = report.split("\n");
    final Matcher header = REGISTRY_HEADER.matcher(lines[0]);
    assertTrue(header.matches(), "first line is not the KSREGISTRY header: " + lines[0]);
    final Set<String> registered = new LinkedHashSet<>();
    if (!"-".equals(header.group(3))) registered.addAll(Arrays.asList(header.group(3).split(",")));
    final Set<String> absent = new LinkedHashSet<>();
    if (!"-".equals(header.group(4))) absent.addAll(Arrays.asList(header.group(4).split(",")));

    String form = null;
    String noProgramReason = null;
    final List<Matcher> laneLines = new ArrayList<>();
    for (String line : lines) {
      Matcher m;
      if ((m = registryRow.matcher(line)).matches()) {
        assertNull(form, row + ": the row is printed twice");
        form = m.group(1);
      } else if ((m = registryNone.matcher(line)).matches()) {
        noProgramReason = m.group(1);
      } else if ((m = registryLane.matcher(line)).matches()) {
        laneLines.add(m);
      }
    }
    assertNotNull(form, row + " is not printed by the row registry: " + report);
    assertEquals("NONE", form, row + " has no central program: its registry form is NONE");
    assertNotNull(noProgramReason, row + " states no reason why it has no central program: " + report);
    assertTrue(noProgramReason.startsWith("no-program"),
        row + " has no program because the row declares none (no-program), not for another reason: "
            + noProgramReason);

    final String cause = "NATIVE_DEFERRED:" + row;
    final Set<String> lanesWithCells = new LinkedHashSet<>();
    for (Matcher lane : laneLines) {
      final String name = lane.group(1);
      final String verdict = lane.group(2);
      if (NOT_IN_ARTIFACT.equals(verdict)) {
        assertTrue(absent.contains(name), name + " is printed NOT_IN_ARTIFACT but the header does not list it absent");
        continue;
      }
      lanesWithCells.add(name);
      final String where = name + "/" + row;
      assertEquals(DEFERRED, verdict, where + ": the plan runs a " + category + " op, a lane neither lowers nor "
          + "declines it: " + lane.group(0));
      assertEquals(cause, lane.group(4), where + ": the cell names its own row as the cause: " + lane.group(0));
      assertExplainsDeferral(lane.group(5), row, category, where);
    }
    assertTrue(registered.containsAll(lanesWithCells),
        "a lane prints a cell for " + row + " but the header does not register it: " + lanesWithCells + " vs "
            + registered);
    assertFalse(!registered.isEmpty() && lanesWithCells.isEmpty(),
        "the artifact registers lanes " + registered + " but none prints a verdict for " + row + ": " + report);
  }

  /**
   * The row sweep of each row: every cell of every registered lane is {@code NATIVE_DEFERRED} with the row-naming cause
   * and the category's explanation -- never {@code NO_ROW}, and never {@code DEVICE_BUILD_UNVERIFIED}, which an op
   * whose native shape function has no static answer (a list handle, a control node) would report if the row's sample
   * were not described from its category -- and each (lane, row) group closes with a {@code COVERAGE_ROW} line whose
   * state is {@code NATIVE_DEFERRED}: every cell deferred, none compiled.
   */
  @ParameterizedTest(name = "{0}")
  @MethodSource("planLevelRows")
  @Timeout(3600)
  public void everyLaneCellOfAPlanLevelRowIsNativeDeferredAndExplainsItsCategory(
      String row, String category, int numInputs) {
    requireRegistered(row);
    final String report = Nd4j.getNativeOps().kernelSpecRowSweepReport(row);
    assertNotNull(report, "kernelSpecRowSweepReport returned null");
    assertFalse(report.startsWith("ROW_SWEEP_ERROR"), report);

    final String quoted = Pattern.quote(row);
    final Pattern coverageCell = Pattern.compile(
        "^COVERAGE (\\S+) " + quoted + " (\\S+) "
            + "(CENTRAL_TYPED_ADMISSION|SUPPLY|DECLINE|NATIVE_DEFERRED|DEVICE_BUILD_UNVERIFIED)(?: (\\S+)(?: (.*))?)?$");
    final Pattern coverageRow = Pattern.compile(
        "^COVERAGE_ROW (\\S+) " + quoted + " (\\S+) compiled=(\\d+) nativeRegion=(\\d+) dtypes=(\\d+) mapped=(\\d+) "
            + "unknown=(\\d+)$");

    final String cause = "NATIVE_DEFERRED:" + row;
    final Map<String, Set<String>> dtypesByEngine = new LinkedHashMap<>();
    final Map<String, Matcher> rowLineByEngine = new LinkedHashMap<>();
    for (String line : report.split("\n")) {
      Matcher m;
      if ((m = coverageCell.matcher(line)).matches()) {
        final String where = m.group(1) + "/" + row + "/" + m.group(2);
        assertEquals(DEFERRED, m.group(3), where + ": " + line);
        assertEquals(cause, m.group(4), where + ": the cause is not the row's own name: " + line);
        assertExplainsDeferral(m.group(5), row, category, where);
        assertTrue(dtypesByEngine.computeIfAbsent(m.group(1), k -> new LinkedHashSet<>()).add(m.group(2)),
            where + ": the cell is printed twice");
      } else if ((m = coverageRow.matcher(line)).matches()) {
        assertNull(rowLineByEngine.put(m.group(1), m), m.group(1) + ": two COVERAGE_ROW lines for " + row);
      }
    }
    assertFalse(dtypesByEngine.isEmpty(), "no lane printed a COVERAGE cell for " + row + ": " + report);
    for (Map.Entry<String, Set<String>> engine : dtypesByEngine.entrySet()) {
      final Matcher closing = rowLineByEngine.get(engine.getKey());
      assertNotNull(closing, engine.getKey() + ": no COVERAGE_ROW line closes the cells of " + row);
      assertEquals(DEFERRED, closing.group(2), engine.getKey() + ": the row state of a " + category
          + " op is NATIVE_DEFERRED: " + closing.group(0));
      assertEquals("0", closing.group(3), engine.getKey() + ": a " + category + " op compiles on no lane: "
          + closing.group(0));
      assertEquals("0", closing.group(4), engine.getKey() + ": a " + category + " op is no native region: "
          + closing.group(0));
      assertEquals(String.valueOf(engine.getValue().size()), closing.group(5),
          engine.getKey() + ": COVERAGE_ROW counts the cells printed for the row: " + closing.group(0));
    }
    assertEquals(dtypesByEngine.keySet(), rowLineByEngine.keySet(),
        "every engine with cells closes with its COVERAGE_ROW");
  }

  /**
   * The catalog census, whose denominator is the native identities: {@code declarable/<row>} joins its row (the
   * {@code COVERAGE_NATIVE} row column is the row, not {@code -}), and every lane's identity cell is never
   * {@code NO_ROW}, never admitted and never a production route. Every cell of a dtype in the row's effective dtype
   * universe ({@link KernelSpecContract#getDtypes()}, the one mask every sweep uses) is {@code NATIVE_DEFERRED} with
   * the row-naming cause and the category's explanation, where it was a {@code NO_ROW} decline; a cell of a dtype
   * outside that universe is the row's own {@code ROW_DTYPE_MASK} decline, never {@code NATIVE_DEFERRED}.
   */
  @ParameterizedTest(name = "{0}")
  @MethodSource("planLevelRows")
  @Timeout(3600)
  public void planLevelRowIsNoLongerNoRowInTheCatalogCensus(String row, String category, int numInputs) {
    final KernelSpecContract contract = requireRegistered(row);
    final Set<String> universe = new LinkedHashSet<>();
    for (DataType dtype : contract.getDtypes()) universe.add(dtypeToken(dtype));
    assertFalse(universe.isEmpty(), row + ": the row states no dtype universe");

    // The row's own sweep carries the COVERAGE_NATIVE / COVERAGE_NATIVE_LANE lines of the identities that join it.
    final String report = Nd4j.getNativeOps().kernelSpecRowSweepReport(row);
    assertNotNull(report, "kernelSpecRowSweepReport returned null");
    assertFalse(report.startsWith("ROW_SWEEP_ERROR"), report);

    final String identity = "declarable/" + row;
    final String quoted = Pattern.quote(row);
    final Pattern nativeIdentity = Pattern.compile(
        "^COVERAGE_NATIVE " + Pattern.quote(identity) + " (?:DECLARABLE|LOGIC) " + quoted + " \\S+ \\S+ (\\S+) (\\S+)$");
    final Pattern nativeLane = Pattern.compile(
        "^COVERAGE_NATIVE_LANE (\\S+) " + Pattern.quote(identity) + " (\\S+) (\\d) (\\d) (\\d) (\\d) (\\S+) (\\S+) (.*)$");

    final String cause = "NATIVE_DEFERRED:" + row;
    String identityRow = null;
    int laneCells = 0;
    int deferredCells = 0;
    for (String line : report.split("\n")) {
      Matcher m;
      if ((m = nativeIdentity.matcher(line)).matches()) {
        assertNull(identityRow, identity + " is enumerated twice");
        identityRow = m.group(2);
      } else if ((m = nativeLane.matcher(line)).matches()) {
        laneCells++;
        final String key = m.group(2);
        // Keyed rows (e.g. set_seed, whose free D_ARG(0) selects scalar float output: I32>F32) emit
        // "<base>><target>" tokens; the row's effective dtype universe holds the swept base dtype.
        final int arrow = key.indexOf('>');
        final String baseDtype = arrow >= 0 ? key.substring(0, arrow) : key;
        final String where = m.group(1) + "/" + identity + "/" + key;
        assertEquals("1", m.group(3), where + ": the identity has no registered row (NO_ROW): " + line);
        assertEquals("0", m.group(4), where + ": a " + category + " op is never admitted by a lane: " + line);
        assertEquals("0", m.group(6), where + ": a " + category + " op is not a production route of a lane: " + line);
        if (universe.contains(baseDtype)) {
          assertEquals(DEFERRED, m.group(7), where + ": " + line);
          assertEquals(cause, m.group(8), where + ": the cause is not the row's own name: " + line);
          assertExplainsDeferral(m.group(9), row, category, where);
          deferredCells++;
        } else {
          // A base dtype outside the row's universe (a dtype with no mask bit -- F8, F8_E5M2, UTF8/16/32 -- or one
          // the op's own DECLARE_TYPES refuses): the row's mask declines it before any plan-level verdict exists.
          assertFalse(DEFERRED.equals(m.group(7)), where + ": a dtype outside the row's mask is declined: " + line);
          assertFalse("NO_ROW".equals(m.group(8)), where + ": the identity has no registered row (NO_ROW): " + line);
        }
      }
    }
    assertEquals(row, identityRow, identity + " does not join its KernelSpec row in the COVERAGE_NATIVE line");
    assertTrue(laneCells > 0, "no lane carries a COVERAGE_NATIVE_LANE cell for " + identity);
    assertTrue(deferredCells > 0, "no lane defers a dtype cell of " + identity + " to the plan");
  }
}
