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
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.factory.Nd4j;

/**
 * The KernelSpec row registry (ADR-0184), printed straight from the native code dispatch runs:
 * {@code kernelSpecRowRegistryReport} (libnd4j graph/reference/KernelSpecRowRegistry.h). Per row it
 * states whether the row is a composition over primitives (BODY), an op-shaped kind a C++ recipe
 * builds (RECIPE) or has no central program (NONE); the ExprOps and TensorOps its program asks;
 * one verdict per lowering lane of this build, NOT_IN_ARTIFACT for the lanes another build
 * compiles; and the vendor function each registered vendor helper resolves.
 *
 * <p>Run one row or a few:
 * <pre>
 * cd platform-tests &amp;&amp; mvn test -Dbackend.artifactId=nd4j-native -Dtest=KernelSpecRowRegistryTest \
 *     -Dnd4j.kernelspec.registry.rows=softmax,conv2d 2&gt;&amp;1 | tee /tmp/ks-registry.log
 * </pre>
 * Leave the rows property unset for every row; set {@code nd4j.kernelspec.registry.file} to also
 * write the text to a file. The test checks the report is well formed; the content is the answer.
 *
 * <p>The decode-critical op set (ADR-0151 section 9, libnd4j graph/kernelspec/DecodeCriticalOps.h) per backend
 * artifact: {@link #printDecodeCriticalCoverage()} prints every member op with its row status (ROW with its form,
 * NO_ROW with the reason, or ALIAS), the evidence that put it in the set, its per-lane admission (admitted =
 * CENTRAL_TYPED_ADMISSION alone; supplied, native, deferred and unverified apart) and the set's per-lane, per-dtype
 * summary. The artifact is the {@code -Dbackend.artifactId} of the build under test; one command per artifact:
 * <pre>
 * cd platform-tests &amp;&amp; mvn test -Dbackend.artifactId=nd4j-native \
 *     -Dtest=KernelSpecRowRegistryTest#printDecodeCriticalCoverage \
 *     -Dnd4j.kernelspec.registry.file=/tmp/decode-critical-nd4j-native.txt 2&gt;&amp;1 | tee /tmp/decode-critical-nd4j-native.log
 * cd platform-tests &amp;&amp; mvn test -Dbackend.artifactId=nd4j-cuda-12.9 \
 *     -Dtest=KernelSpecRowRegistryTest#printDecodeCriticalCoverage \
 *     -Dnd4j.kernelspec.registry.file=/tmp/decode-critical-nd4j-cuda-12.9.txt 2&gt;&amp;1 | tee /tmp/decode-critical-nd4j-cuda-12.9.log
 * cd platform-tests &amp;&amp; mvn test -Dbackend.artifactId=nd4j-vulkan \
 *     -Dtest=KernelSpecRowRegistryTest#printDecodeCriticalCoverage \
 *     -Dnd4j.kernelspec.registry.file=/tmp/decode-critical-nd4j-vulkan.txt 2&gt;&amp;1 | tee /tmp/decode-critical-nd4j-vulkan.log
 * cd platform-tests &amp;&amp; mvn test -Dbackend.artifactId=nd4j-tpu \
 *     -Dtest=KernelSpecRowRegistryTest#printDecodeCriticalCoverage \
 *     -Dnd4j.kernelspec.registry.file=/tmp/decode-critical-nd4j-tpu.txt 2&gt;&amp;1 | tee /tmp/decode-critical-nd4j-tpu.log
 * cd platform-tests &amp;&amp; mvn test -Dbackend.artifactId=nd4j-levelzero \
 *     -Dtest=KernelSpecRowRegistryTest#printDecodeCriticalCoverage \
 *     -Dnd4j.kernelspec.registry.file=/tmp/decode-critical-nd4j-levelzero.txt 2&gt;&amp;1 | tee /tmp/decode-critical-nd4j-levelzero.log
 * </pre>
 * {@code nd4j.kernelspec.registry.set} chooses the set (default {@code decode-critical}, the one set the native library
 * names). The same member rows with their primitives and vendor lines come from {@link #printRowRegistry()} with
 * {@code -Dnd4j.kernelspec.registry.rows=@decode-critical}. The test fails when the set's own table is unsound (an alias
 * or a repeated op) or the summary block disagrees with the per-row lane lines; it does not fail on coverage, the
 * numbers are the answer.
 */
@Tag(TagNames.SAMEDIFF)
public class KernelSpecRowRegistryTest {

  private static final Pattern HEADER =
      Pattern.compile("^KSREGISTRY artifact=(\\S+) rows=(\\d+) lanes=(\\S+) absentLanes=(\\S+)$");
  private static final Pattern ROW =
      Pattern.compile("^KSROW (\\S+) form=(BODY|RECIPE|NONE) kinds=(\\S+) region=(\\S+) bodyInputs=(\\S+) outputs=(\\d+) rows=(\\S+)$");
  private static final Pattern NONE = Pattern.compile("^KSROW_NONE (\\S+) (.+)$");
  private static final Pattern PRIMITIVES =
      Pattern.compile("^KSROW_PRIMITIVES (\\S+) expr=(\\S+) tensor=(\\S+) tensorExpanded=(\\S+)( exprIncomplete=.+)?$");
  private static final Pattern LANE = Pattern.compile("^KSROW_LANE (\\S+) (\\S+) (\\S+)( .*)?$");
  private static final Pattern VENDOR = Pattern.compile("^KSROW_VENDOR (\\S+) (.+)$");
  private static final Pattern VENDOR_DECLINE = Pattern.compile("^KSROW_VENDOR_DECLINE (\\S+) (\\S+) (\\S+) (.*)$");
  private static final Pattern END =
      Pattern.compile("^KSREGISTRY_END rows=(\\d+) body=(\\d+) recipe=(\\d+) none=(\\d+)$");

  // The decode-critical op set's lines (graph/kernelspec/DecodeCriticalOps.h): the marker under a member row's
  // KSROW, and the summary block a selection of the whole set carries before KSREGISTRY_END.
  private static final Pattern DECODE_MARKER = Pattern.compile(
      "^KSROW_DECODE_CRITICAL (\\S+) evidence=(MEASURED|DERIVED|CONDITIONAL) paths=(\\S+) because=(.+)$");
  private static final Pattern DECODE_SET = Pattern.compile(
      "^COVERAGE_DECODE_CRITICAL_SET members=(\\d+) rows=(\\d+) noRow=(\\d+) alias=(\\d+) measured=(\\d+) derived=(\\d+)"
          + " conditional=(\\d+) problems=(\\d+)$");
  private static final Pattern DECODE_NO_ROW = Pattern.compile(
      "^COVERAGE_DECODE_CRITICAL_NO_ROW (\\S+) reason=(NO_KERNELSPEC_ROW) declarable=(yes|no)"
          + " evidence=(MEASURED|DERIVED|CONDITIONAL) paths=(\\S+) because=(.+)$");
  private static final Pattern DECODE_ALIAS =
      Pattern.compile("^COVERAGE_DECODE_CRITICAL_ALIAS (\\S+) rowName=(\\S+)$");
  private static final Pattern DECODE_LANE = Pattern.compile(
      "^COVERAGE_DECODE_CRITICAL_LANE (\\S+) (\\S+) cells=(\\d+) admitted=(\\d+) supplied=(\\d+) native=(\\d+)"
          + " deferred=(\\d+) unverified=(\\d+)$");
  private static final Pattern DECODE_LANE_TOTAL = Pattern.compile(
      "^COVERAGE_DECODE_CRITICAL_LANE_TOTAL (\\S+) members=(\\d+) implemented=(\\d+) nativeRegion=(\\d+)"
          + " deviceUnverified=(\\d+) nativeDeferred=(\\d+) native=(\\d+) unswept=(\\d+) noRow=(\\d+) alias=(\\d+)$");
  private static final Pattern DECODE_END =
      Pattern.compile("^COVERAGE_DECODE_CRITICAL_END members=(\\d+) rows=(\\d+) noRow=(\\d+) alias=(\\d+)$");

  /** The one row set the native library names: the selection token is {@code "@" + DECODE_CRITICAL_SET}. */
  private static final String DECODE_CRITICAL_SET = "decode-critical";

  /** The lane verdicts of a KSROW_LANE line, in the order the per-op digest lists them. */
  private static final String[] LANE_VERDICTS =
      {"CENTRAL_TYPED_ADMISSION", "SUPPLY", "DECLINE", "NATIVE_DEFERRED", "DEVICE_BUILD_UNVERIFIED"};

  @Test
  @Timeout(3600)
  public void printRowRegistry() throws IOException {
    final String rows = System.getProperty(ND4JSystemProperties.KERNELSPEC_REGISTRY_ROWS, "");
    final String report = Nd4j.getNativeOps().kernelSpecRowRegistryReport(rows);
    assertNotNull(report, "kernelSpecRowRegistryReport returned null");
    System.out.println(report);
    final String file = System.getProperty(ND4JSystemProperties.KERNELSPEC_REGISTRY_FILE);
    if (file != null && !file.isEmpty()) {
      final Path path = Paths.get(file);
      if (path.getParent() != null) Files.createDirectories(path.getParent());
      Files.write(path, report.getBytes(StandardCharsets.UTF_8));
    }
    assertFalse(report.startsWith("KSREGISTRY_ERROR"), report);

    final List<String> lines = Arrays.asList(report.split("\n"));
    final Matcher header = HEADER.matcher(lines.get(0));
    assertTrue(header.matches(), "first line is not the KSREGISTRY header: " + lines.get(0));
    final int declaredRows = Integer.parseInt(header.group(2));
    final Set<String> absentLanes = new LinkedHashSet<>();
    if (!"-".equals(header.group(4))) absentLanes.addAll(Arrays.asList(header.group(4).split(",")));

    // Per row: its form, whether it stated its primitives or why it has none, and which absent lanes it named.
    final Map<String, String> forms = new LinkedHashMap<>();
    final Map<String, Boolean> explained = new LinkedHashMap<>();
    final Map<String, Set<String>> notInArtifact = new LinkedHashMap<>();
    final List<String> malformed = new ArrayList<>();
    Matcher end = null;
    for (String line : lines.subList(1, lines.size())) {
      if (line.isEmpty()) continue;
      Matcher m;
      if ((m = ROW.matcher(line)).matches()) {
        assertFalse(forms.containsKey(m.group(1)), "row printed twice: " + m.group(1));
        forms.put(m.group(1), m.group(2));
        explained.put(m.group(1), false);
        notInArtifact.put(m.group(1), new LinkedHashSet<>());
      } else if ((m = NONE.matcher(line)).matches() || (m = PRIMITIVES.matcher(line)).matches()) {
        assertTrue(forms.containsKey(m.group(1)), "line before its KSROW: " + line);
        explained.put(m.group(1), true);
      } else if ((m = LANE.matcher(line)).matches()) {
        assertTrue(forms.containsKey(m.group(1)), "line before its KSROW: " + line);
        if ("NOT_IN_ARTIFACT".equals(m.group(3))) notInArtifact.get(m.group(1)).add(m.group(2));
      } else if ((m = VENDOR_DECLINE.matcher(line)).matches() || (m = VENDOR.matcher(line)).matches()) {
        assertTrue(forms.containsKey(m.group(1)), "line before its KSROW: " + line);
      } else if ((m = END.matcher(line)).matches()) {
        end = m;
      } else if ((m = DECODE_MARKER.matcher(line)).matches()) {
        assertTrue(forms.containsKey(m.group(1)), "line before its KSROW: " + line);
      } else if (DECODE_SET.matcher(line).matches() || DECODE_NO_ROW.matcher(line).matches()
          || DECODE_ALIAS.matcher(line).matches() || DECODE_LANE.matcher(line).matches()
          || DECODE_LANE_TOTAL.matcher(line).matches() || DECODE_END.matcher(line).matches()) {
        // The decode-critical summary block of a selection that named the whole set; printDecodeCriticalCoverage
        // checks its content.
      } else {
        malformed.add(line);
      }
    }
    assertTrue(malformed.isEmpty(), "lines outside the KSREGISTRY grammar: " + malformed);
    assertNotNull(end, "no KSREGISTRY_END line");
    assertEquals(declaredRows, forms.size(), "header rows= differs from the KSROW lines");
    assertEquals(declaredRows, Integer.parseInt(end.group(1)), "KSREGISTRY_END rows= differs from the header");
    final long body = forms.values().stream().filter("BODY"::equals).count();
    final long recipe = forms.values().stream().filter("RECIPE"::equals).count();
    final long none = forms.values().stream().filter("NONE"::equals).count();
    assertEquals(body, Long.parseLong(end.group(2)), "body count");
    assertEquals(recipe, Long.parseLong(end.group(3)), "recipe count");
    assertEquals(none, Long.parseLong(end.group(4)), "none count");
    assertTrue(declaredRows > 0, "the registry names no row");
    for (Map.Entry<String, Boolean> row : explained.entrySet())
      assertTrue(row.getValue(), "row " + row.getKey() + " states neither its primitives nor why it has none");
    for (Map.Entry<String, Set<String>> row : notInArtifact.entrySet())
      assertEquals(absentLanes, row.getValue(), "row " + row.getKey() + " does not name every lane this build lacks");
    if (!rows.isEmpty()) {
      final Set<String> asked = new LinkedHashSet<>();
      boolean namesSet = false;
      for (String name : rows.split(",")) {
        if (name.trim().isEmpty()) continue;
        asked.add(name.trim());
        namesSet |= name.trim().startsWith("@");
      }
      // A set token stands for the rows of that set that exist; printDecodeCriticalCoverage checks that expansion.
      if (!namesSet)
        assertEquals(asked, new LinkedHashSet<>(forms.keySet()), "the printed rows differ from the named ones");
    }
  }

  /** One member op of the decode-critical set, as the registry report states it. */
  private static final class DecodeOp {
    String status = "ROW";
    String form = "-";
    String reason = "-";
    String evidence = "-";
    String paths = "-";
    /** lane -> lane verdict -> dtypes, in report order. */
    final Map<String, Map<String, Set<String>>> lanes = new LinkedHashMap<>();
  }

  /** The lanes of {@code op} with {@code verdict}, as {@code lane[dtype,dtype];lane[...]}; "-" when none. */
  private static String laneDigest(DecodeOp op, String verdict) {
    final List<String> parts = new ArrayList<>();
    for (Map.Entry<String, Map<String, Set<String>>> lane : op.lanes.entrySet()) {
      final Set<String> dtypes = lane.getValue().get(verdict);
      if (dtypes != null && !dtypes.isEmpty()) parts.add(lane.getKey() + "[" + String.join(",", dtypes) + "]");
    }
    return parts.isEmpty() ? "-" : String.join(";", parts);
  }

  /**
   * The decode-critical op set (ADR-0151 section 9) of this backend artifact: per member op its row status, the
   * evidence that put it in the set, and per lane the dtypes that are admitted (CENTRAL_TYPED_ADMISSION alone), supplied
   * (the native op running as the lane's native region), native (the lane declines and the native op runs), deferred
   * and unverified; then the set's own summary block (per lane and dtype, plus the members with no row). Printed, and
   * written to {@code nd4j.kernelspec.registry.file} when set.
   *
   * <p>The checks are on the report's form and on the two renderings agreeing: the set's summary counts must equal the
   * counts recomputed from the per-row lane lines, every member is a row, a NO_ROW or an alias, and the set's table
   * is sound (no alias, no repeated op). A member that is not admitted on a lane is a finding of the report, not a
   * failure of this test.
   */
  @Test
  @Timeout(3600)
  public void printDecodeCriticalCoverage() throws IOException {
    final String set = System.getProperty(ND4JSystemProperties.KERNELSPEC_REGISTRY_SET, DECODE_CRITICAL_SET);
    assertEquals(DECODE_CRITICAL_SET, set, "the native library names one row set");
    final String report = Nd4j.getNativeOps().kernelSpecRowRegistryReport("@" + set);
    assertNotNull(report, "kernelSpecRowRegistryReport returned null");
    assertFalse(report.startsWith("KSREGISTRY_ERROR"), report);

    final List<String> lines = Arrays.asList(report.split("\n"));
    final Matcher header = HEADER.matcher(lines.get(0));
    assertTrue(header.matches(), "first line is not the KSREGISTRY header: " + lines.get(0));

    final Map<String, DecodeOp> ops = new TreeMap<>();
    final List<String> summary = new ArrayList<>();
    final Map<String, long[]> blockCells = new LinkedHashMap<>();  // "lane dtype" -> cells, admitted, supplied, native, deferred, unverified
    final Map<String, Matcher> laneTotals = new LinkedHashMap<>();
    final List<String> malformed = new ArrayList<>();
    Matcher setLine = null;
    Matcher blockEnd = null;
    Matcher registryEnd = null;
    for (String line : lines.subList(1, lines.size())) {
      if (line.isEmpty()) continue;
      Matcher m;
      if ((m = ROW.matcher(line)).matches()) {
        final DecodeOp op = new DecodeOp();
        op.form = m.group(2);
        assertTrue(ops.put(m.group(1), op) == null, "op printed twice: " + m.group(1));
      } else if ((m = DECODE_MARKER.matcher(line)).matches()) {
        final DecodeOp op = ops.get(m.group(1));
        assertNotNull(op, "marker before its KSROW: " + line);
        op.evidence = m.group(2);
        op.paths = m.group(3);
      } else if ((m = LANE.matcher(line)).matches()) {
        final DecodeOp op = ops.get(m.group(1));
        assertNotNull(op, "line before its KSROW: " + line);
        if ("NOT_IN_ARTIFACT".equals(m.group(3))) continue;
        final String dtypes = m.group(4) == null ? "" : m.group(4).trim().split(" ")[0];
        assertFalse(dtypes.isEmpty(), "lane line without dtypes: " + line);
        op.lanes.computeIfAbsent(m.group(2), key -> new LinkedHashMap<String, Set<String>>())
            .computeIfAbsent(m.group(3), key -> new LinkedHashSet<String>())
            .addAll(Arrays.asList(dtypes.split(",")));
      } else if ((m = DECODE_SET.matcher(line)).matches()) {
        assertTrue(setLine == null, "two COVERAGE_DECODE_CRITICAL_SET lines");
        setLine = m;
        summary.add(line);
      } else if ((m = DECODE_NO_ROW.matcher(line)).matches()) {
        final DecodeOp op = new DecodeOp();
        op.status = "NO_ROW";
        op.reason = m.group(2);
        op.evidence = m.group(4);
        op.paths = m.group(5);
        assertTrue(ops.put(m.group(1), op) == null, "op printed twice: " + m.group(1));
        summary.add(line);
      } else if ((m = DECODE_ALIAS.matcher(line)).matches()) {
        final DecodeOp op = new DecodeOp();
        op.status = "ALIAS";
        op.reason = "alias_of_" + m.group(2);
        assertTrue(ops.put(m.group(1), op) == null, "op printed twice: " + m.group(1));
        summary.add(line);
      } else if ((m = DECODE_LANE.matcher(line)).matches()) {
        final long[] counts = new long[6];
        for (int i = 0; i < counts.length; i++) counts[i] = Long.parseLong(m.group(3 + i));
        assertTrue(blockCells.put(m.group(1) + " " + m.group(2), counts) == null, "lane cell printed twice: " + line);
        summary.add(line);
      } else if ((m = DECODE_LANE_TOTAL.matcher(line)).matches()) {
        assertTrue(laneTotals.put(m.group(1), m) == null, "lane total printed twice: " + line);
        summary.add(line);
      } else if ((m = DECODE_END.matcher(line)).matches()) {
        blockEnd = m;
        summary.add(line);
      } else if ((m = END.matcher(line)).matches()) {
        registryEnd = m;
      } else if (!NONE.matcher(line).matches() && !PRIMITIVES.matcher(line).matches()
          && !VENDOR.matcher(line).matches() && !VENDOR_DECLINE.matcher(line).matches()) {
        malformed.add(line);
      }
    }

    final StringBuilder text = new StringBuilder();
    text.append("DECODE_CRITICAL_REPORT artifact=").append(header.group(1)).append(" set=").append(set)
        .append(" lanes=").append(header.group(3)).append(" absentLanes=").append(header.group(4)).append('\n');
    for (Map.Entry<String, DecodeOp> entry : ops.entrySet()) {
      final DecodeOp op = entry.getValue();
      text.append("DECODE_CRITICAL_OP ").append(entry.getKey()).append(" status=").append(op.status)
          .append(" form=").append(op.form).append(" reason=").append(op.reason)
          .append(" evidence=").append(op.evidence).append(" paths=").append(op.paths)
          .append(" admitted=").append(laneDigest(op, "CENTRAL_TYPED_ADMISSION"))
          .append(" supplied=").append(laneDigest(op, "SUPPLY"))
          .append(" native=").append(laneDigest(op, "DECLINE"))
          .append(" deferred=").append(laneDigest(op, "NATIVE_DEFERRED"))
          .append(" unverified=").append(laneDigest(op, "DEVICE_BUILD_UNVERIFIED")).append('\n');
    }
    for (String line : summary) text.append(line).append('\n');
    text.append("DECODE_CRITICAL_REPORT_END ops=").append(ops.size()).append('\n');
    final String printed = text.toString();
    System.out.println(printed);
    final String file = System.getProperty(ND4JSystemProperties.KERNELSPEC_REGISTRY_FILE);
    if (file != null && !file.isEmpty()) {
      final Path path = Paths.get(file);
      if (path.getParent() != null) Files.createDirectories(path.getParent());
      Files.write(path, printed.getBytes(StandardCharsets.UTF_8));
    }

    assertTrue(malformed.isEmpty(), "lines outside the KSREGISTRY grammar: " + malformed);
    assertNotNull(registryEnd, "no KSREGISTRY_END line");
    assertNotNull(setLine, "no COVERAGE_DECODE_CRITICAL_SET line: the selection did not name the whole set");
    assertNotNull(blockEnd, "no COVERAGE_DECODE_CRITICAL_END line");
    final int members = Integer.parseInt(setLine.group(1));
    final int withRow = Integer.parseInt(setLine.group(2));
    final int noRow = Integer.parseInt(setLine.group(3));
    final int alias = Integer.parseInt(setLine.group(4));
    final int problems = Integer.parseInt(setLine.group(8));
    assertEquals(members, withRow + noRow + alias, "members differ from rows + noRow + alias");
    assertEquals(members, ops.size(), "the printed ops differ from the set's members");
    assertEquals(withRow, ops.values().stream().filter(op -> "ROW".equals(op.status)).count(), "ROW members");
    assertEquals(noRow, ops.values().stream().filter(op -> "NO_ROW".equals(op.status)).count(), "NO_ROW members");
    assertEquals(alias, ops.values().stream().filter(op -> "ALIAS".equals(op.status)).count(), "ALIAS members");
    assertEquals(withRow, Integer.parseInt(header.group(2)), "KSREGISTRY rows= differs from the member rows");
    assertEquals(withRow, Integer.parseInt(registryEnd.group(1)), "KSREGISTRY_END rows= differs from the member rows");
    assertEquals(members, Integer.parseInt(blockEnd.group(1)), "COVERAGE_DECODE_CRITICAL_END members=");
    assertEquals(withRow, Integer.parseInt(blockEnd.group(2)), "COVERAGE_DECODE_CRITICAL_END rows=");
    assertEquals(noRow, Integer.parseInt(blockEnd.group(3)), "COVERAGE_DECODE_CRITICAL_END noRow=");
    assertEquals(alias, Integer.parseInt(blockEnd.group(4)), "COVERAGE_DECODE_CRITICAL_END alias=");
    assertEquals(0, alias, "decode-critical members that are an alias of another row: fix the set's table");
    assertEquals(0, problems, "the decode-critical table reports defects");
    for (Map.Entry<String, DecodeOp> entry : ops.entrySet()) {
      final DecodeOp op = entry.getValue();
      assertNotEquals("-", op.evidence, "member " + entry.getKey() + " states no evidence");
      assertNotEquals("-", op.paths, "member " + entry.getKey() + " states no decode path");
    }

    // The set's per-lane totals add up to its members, on every lane.
    for (Matcher total : laneTotals.values()) {
      long states = 0;
      for (int i = 3; i <= 10; i++) states += Long.parseLong(total.group(i));
      assertEquals(members, Long.parseLong(total.group(2)), "lane total members: " + total.group());
      assertEquals(members, states, "lane total states do not add up to the members: " + total.group());
    }

    // The summary block and the per-row KSROW_LANE lines are two renderings of the same cells: recount the cells from
    // the lane lines and compare them with the block, lane by lane and dtype by dtype.
    final Map<String, long[]> recounted = new LinkedHashMap<>();
    for (DecodeOp op : ops.values()) {
      for (Map.Entry<String, Map<String, Set<String>>> lane : op.lanes.entrySet()) {
        for (Map.Entry<String, Set<String>> verdict : lane.getValue().entrySet()) {
          final int column = Arrays.asList(LANE_VERDICTS).indexOf(verdict.getKey());
          assertTrue(column >= 0, "unknown lane verdict " + verdict.getKey() + " on lane " + lane.getKey());
          for (String dtype : verdict.getValue()) {
            final int arrow = dtype.indexOf('>');
            final String col = arrow >= 0 ? dtype.substring(0, arrow) : dtype;
            final long[] counts = recounted.computeIfAbsent(lane.getKey() + " " + col, key -> new long[6]);
            counts[0]++;
            counts[1 + column]++;
          }
        }
      }
    }
    assertEquals(recounted.keySet(), blockCells.keySet(), "the summary names other (lane, dtype) pairs than the lane lines");
    for (Map.Entry<String, long[]> cell : recounted.entrySet())
      assertEquals(Arrays.toString(cell.getValue()), Arrays.toString(blockCells.get(cell.getKey())),
          "summary cells/admitted/supplied/native/deferred/unverified of " + cell.getKey());
  }

  /**
   * A row-set token the native library does not name is an error, never an empty selection that would read as "every
   * row" (DecodeCriticalOps.cpp {@code expandRowSelection} throws, and the native entry point answers one
   * {@code KSREGISTRY_ERROR} line that names the token).
   */
  @Test
  @Timeout(3600)
  public void unknownRowSetTokenIsARegistryError() {
    final String token = "@no-such-set";
    final String report = Nd4j.getNativeOps().kernelSpecRowRegistryReport(token);
    assertNotNull(report, "kernelSpecRowRegistryReport returned null");
    assertTrue(report.startsWith("KSREGISTRY_ERROR"), "an unknown row set is not a registry error: " + report);
    assertTrue(report.contains(token), "the error does not name the unknown row set " + token + ": " + report);
  }

  /** The carried-input convolution schedule's program (ProgramPrimitives.cpp CONVOLUTION: the base tokens, WIDEN, and
   *  the LOOP fold of CONVOLUTION_ACCUMULATES). */
  private static final String[] CARRIED_CONVOLUTION_TOKENS =
      {"OFFSET", "TAKE", "BROADCAST", "FILL", "NARROW", "SELECT", "LOOP", "WIDEN"};

  /** The lanes that present one position per invocation and declare the per-lane masked store (WHEN, PER_LANE). */
  private static final String[] PER_LANE_STORE_LANES =
      {"cpu_mlir", "hexagon", "nvrtc", "ptx", "triton", "vulkan", "levelzero"};

  /** The whole-space lanes, which store each output whole. */
  private static final String[] WHOLE_SPACE_LANES = {"mlx", "stablehlo"};

  /** Whether the lane has a census line of {@code row} with {@code verdict}. */
  private static boolean hasVerdict(Map<String, List<Matcher>> lanes, String row, String lane, String verdict) {
    for (Matcher cell : lanes.getOrDefault(row, Collections.<Matcher>emptyList()))
      if (lane.equals(cell.group(2)) && verdict.equals(cell.group(3))) return true;
    return false;
  }

  /**
   * causal_conv1d and causal_conv1d_with_prefix are central rows with programs on the carried-input convolution
   * schedule (ConvolutionSchedule.h's ConvolutionCarry): a convolution kind, their output counts (activations and
   * retained history; plus the prefix snapshot), a census cell per lane that is never {@code NO_ROW}.
   *
   * <p>The report's TENSOR list is the whole-presentation closure, and it is the same carried program for both rows
   * (the OUTPUT, STATE and snapshot stages) with no masked store. The snapshot's slots beyond actualLen are untouched
   * (native's output is not FULLY_WRITING, so it arrives pre-zeroed): a whole-space presentation stores each output
   * whole and writes SELECT(covered, element, 0) there -- the SELECT and FILL the carried program already holds -- so
   * the snapshot adds nothing to its closure. On the per-position presentation the snapshot additionally asks the
   * masked per-lane store (WHEN), which every lane that declares it admits as soon as it admits causal_conv1d; and a
   * whole-space lane that admits causal_conv1d admits the snapshot row too.
   */
  @Test
  @Timeout(3600)
  public void carriedConvolutionRowsHaveCentralPrograms() {
    final String causal = "causal_conv1d";
    final String prefix = "causal_conv1d_with_prefix";
    final String report = Nd4j.getNativeOps().kernelSpecRowRegistryReport(causal + "," + prefix);
    assertNotNull(report, "kernelSpecRowRegistryReport returned null");
    assertFalse(report.startsWith("KSREGISTRY_ERROR"), report);

    final Map<String, Matcher> printed = new LinkedHashMap<>();
    final Map<String, Set<String>> tensors = new LinkedHashMap<>();
    final Map<String, List<Matcher>> lanes = new LinkedHashMap<>();
    for (String line : report.split("\n")) {
      Matcher m;
      if ((m = ROW.matcher(line)).matches()) {
        printed.put(m.group(1), m);
      } else if ((m = PRIMITIVES.matcher(line)).matches()) {
        tensors.put(m.group(1), new LinkedHashSet<>(Arrays.asList(m.group(3).split(","))));
      } else if ((m = LANE.matcher(line)).matches()) {
        lanes.computeIfAbsent(m.group(1), k -> new ArrayList<>()).add(m);
      }
    }

    for (String row : new String[] {causal, prefix}) {
      final Matcher header = printed.get(row);
      assertNotNull(header, row + " is not a registered KernelSpec row: " + report);
      assertNotEquals("NONE", header.group(2), row + " has no central program: " + report);
      assertTrue(header.group(3).contains("CONVOLUTION"), row + " is not a convolution-kind row: " + header.group(0));
      assertEquals(row.equals(prefix) ? "3" : "2", header.group(6),
          row + " output count (activations, retained history" + (row.equals(prefix) ? ", prefix snapshot" : "") + ")");
      assertTrue(tensors.containsKey(row), row + " states no primitives: " + report);
      for (Matcher lane : lanes.getOrDefault(row, Collections.<Matcher>emptyList()))
        assertFalse(lane.group(0).contains("cause=NO_ROW"), "census answers NO_ROW for a registered row: " + lane.group(0));
    }

    for (String row : new String[] {causal, prefix}) {
      for (String token : CARRIED_CONVOLUTION_TOKENS)
        assertTrue(tensors.get(row).contains(token), row + " program lacks " + token + ": " + tensors.get(row));
      assertFalse(tensors.get(row).contains("WHEN"),
          row + "'s whole-presentation closure asks no masked store (the snapshot is a SELECT over a zero base): "
              + tensors.get(row));
    }
    assertEquals(tensors.get(causal), tensors.get(prefix),
        prefix + "'s whole-presentation closure is " + causal + "'s: the snapshot asks nothing more there");

    // The snapshot row is admitted wherever causal_conv1d is: a per-position lane declares the masked per-lane store
    // (WHEN) its snapshot asks, and a whole-space lane stores each output whole (a SELECT over a zero base).
    final List<String> carriedLanes = new ArrayList<>(Arrays.asList(PER_LANE_STORE_LANES));
    carriedLanes.addAll(Arrays.asList(WHOLE_SPACE_LANES));
    for (String lane : carriedLanes) {
      if (!hasVerdict(lanes, causal, lane, "CENTRAL_TYPED_ADMISSION")) continue;
      assertTrue(hasVerdict(lanes, prefix, lane, "CENTRAL_TYPED_ADMISSION"),
          lane + " admits " + causal + " and stores the snapshot (masked per-lane store or zero-base SELECT), so it admits "
              + prefix + ": " + report);
    }
  }
}
