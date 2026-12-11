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
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeSet;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import org.nd4j.linalg.factory.Nd4j;

/**
 * H10 (ADR-0184): the POOL/1 region states only the window programs its vocabulary can express.
 *
 * <p>POOL/1's {@code pool} tuple is (average, backward, includePad, forwardDivides) and its {@code roles} name one data
 * operand, the one gradient operand a backward row binds, and one pooled result. A forward p-norm pool shares the tuple of a
 * forward max pool (no attribute carries its exponent or epsilon); adaptive_maxpool2d_bp_bp binds a second operand that is
 * summed at each window's winning taps, and max_pool_with_argmax produces an index result, neither of which a role names.
 * Each of those rows therefore states {@code NONE:POOL/1_<reason>} instead of a region: the central window program still
 * runs them on every lane (dispatchProgramMetadata's region is a vendor-mapping projection only), and no vendor mapping
 * could ever resolve them (every vendor pool entry pins an {@code expansion} and binds one operand and one result).
 *
 * <p>Before the decline moved into the describer, the coverage join could not see that: every float dtype group of
 * pnormpool2d, pnormpool2d_bp and adaptive_maxpool2d_bp_bp read {@code CONDITIONAL} on a PLATFORM_HELPER of every eager
 * backend, which made all three rows conditional on every compiled lane. This test reads the generator's own row-facts
 * lines (the report {@code libnd4j/KERNELSPEC_ROW_FACTS.<artifact>.txt} is regenerated from, never hand-edited), so it states
 * the same facts the join reads.
 */
public class PoolRegionVocabularyTest {

  /** {@code ROWFACT <row> <dtypes> WINDOW <conditions>}: the rows whose window program is a pooling program. */
  private static final Pattern WINDOW_FACT_LINE = Pattern.compile("^ROWFACT (\\S+) (\\S+) WINDOW (\\S+)$");
  /** {@code ROWREGION <row> <dtypes> <KEY>/<revision> | NONE:<reason>} (one line per dtype group). */
  private static final Pattern ROWREGION_LINE = Pattern.compile("^ROWREGION (\\S+) (\\S+) (\\S+)$");
  /** The reasons poolRegionRejection (RowDispatch.cpp) states; every one begins with the region key it cannot state. */
  private static final String NO_POOL_REGION = "NONE:POOL/1_";
  private static final String POOL_REGION = "POOL/1";

  /** Row -> the cause text its no-region reason names (the reason is whitespace-free: spaces are underscores). */
  private static final Map<String, String> UNEXPRESSIBLE = new LinkedHashMap<>();
  static {
    UNEXPRESSIBLE.put("pnormpool2d", "p-norm_exponent_or_epsilon");
    UNEXPRESSIBLE.put("pnormpool2d_bp", "p-norm_exponent_or_epsilon");
    UNEXPRESSIBLE.put("adaptive_maxpool2d_bp_bp", "second_operand_summed_at_the_winning_taps");
    UNEXPRESSIBLE.put("max_pool_with_argmax", "index_result");
  }

  /** Max and average pools, forward and backward, rank 4 and 5: the programs POOL/1 states. */
  private static final List<String> EXPRESSIBLE = Arrays.asList(
      "maxpool2d", "maxpool2d_bp", "maxpool3dnew", "maxpool3dnew_bp",
      "avgpool2d", "avgpool2d_bp", "avgpool3dnew", "avgpool3dnew_bp");

  /** The pooling rows of the report (a WINDOW row whose conditions include WINDOW_POOLING) -> every ROWREGION of theirs. */
  private static Map<String, List<String>> poolRegions;

  /**
   * Reads the declaration report once (it is computed once per process in KernelPrimitiveConformance.cpp, so the cost does
   * not land on whichever test JUnit runs first).
   */
  @BeforeAll
  @Timeout(900)
  public static void readRowFacts() {
    final String report = Nd4j.getNativeOps().kernelSpecPrimitiveDeclarationReport();
    assertTrue(report != null && !report.isEmpty(), "kernelSpecPrimitiveDeclarationReport() returned nothing");
    assertFalse(report.contains("ROWFACT_ERROR"), "row facts could not be computed:\n" + report);

    final Map<String, TreeSet<String>> poolingDtypeGroups = new LinkedHashMap<>();
    for (String line : report.split("\n")) {
      final Matcher fact = WINDOW_FACT_LINE.matcher(line);
      if (fact.matches() && Arrays.asList(fact.group(3).split(",")).contains("WINDOW_POOLING")) {
        poolingDtypeGroups.computeIfAbsent(fact.group(1), k -> new TreeSet<>()).add(fact.group(2));
      }
    }
    assertFalse(poolingDtypeGroups.isEmpty(), "the report states no WINDOW_POOLING row:\n" + report);

    poolRegions = new LinkedHashMap<>();
    for (String row : poolingDtypeGroups.keySet()) poolRegions.put(row, new ArrayList<>());
    for (String line : report.split("\n")) {
      final Matcher region = ROWREGION_LINE.matcher(line);
      if (region.matches()) {
        final TreeSet<String> groups = poolingDtypeGroups.get(region.group(1));
        if (groups != null && groups.contains(region.group(2))) {
          poolRegions.get(region.group(1)).add(region.group(3));
        }
      }
    }
  }

  /**
   * Every dtype group of a p-norm pool, the adaptive second-order gradient and the argmax pool states
   * {@code NONE:POOL/1_<reason>}, and the reason names what POOL/1 lacks for that row.
   */
  @Test
  @Tag("fast")
  @Timeout(120)
  public void windowProgramsPoolRegionCannotExpressStateNoRegion() {
    for (Map.Entry<String, String> entry : UNEXPRESSIBLE.entrySet()) {
      final List<String> regions = poolRegions.get(entry.getKey());
      assertTrue(regions != null && !regions.isEmpty(),
          entry.getKey() + " has no ROWFACT WINDOW WINDOW_POOLING group with a ROWREGION line; pooling rows: " + poolRegions.keySet());
      for (String region : regions) {
        assertTrue(region.startsWith(NO_POOL_REGION),
            entry.getKey() + " must state no POOL/1 region (the key cannot express its program), got " + region);
        assertTrue(region.contains(entry.getValue()),
            entry.getKey() + "'s no-region reason must name " + entry.getValue() + ", got " + region);
      }
    }
  }

  /** A max or an average pool keeps its region in every dtype group: only the programs POOL/1 cannot state decline. */
  @Test
  @Tag("fast")
  @Timeout(120)
  public void maxAndAveragePoolsStatePoolRegion() {
    for (String row : EXPRESSIBLE) {
      final List<String> regions = poolRegions.get(row);
      assertTrue(regions != null && !regions.isEmpty(), row + " is not a WINDOW_POOLING row of this report: " + poolRegions.keySet());
      assertTrue(regions.contains(POOL_REGION), row + " must state " + POOL_REGION + " for the dtypes it pools, got " + regions);
      for (String region : regions)
        assertFalse(region.startsWith(NO_POOL_REGION),
            row + " is a max/average pool POOL/1 states; it must never decline for expressibility, got " + region);
    }
  }

  /**
   * The expressibility decline is exactly the rows above: no other pooling row (a new max or average pool, a resize is not a
   * pooling row at all) loses its region to it.
   */
  @Test
  @Tag("fast")
  @Timeout(120)
  public void onlyUnexpressibleProgramsDeclineTheRegion() {
    final TreeSet<String> declined = new TreeSet<>();
    for (Map.Entry<String, List<String>> entry : poolRegions.entrySet())
      for (String region : entry.getValue())
        if (region.startsWith(NO_POOL_REGION)) declined.add(entry.getKey());
    assertEquals(new TreeSet<>(UNEXPRESSIBLE.keySet()), declined,
        "the pooling rows that decline the POOL/1 region for expressibility; regions per row: " + poolRegions);
  }
}
