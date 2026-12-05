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
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import org.nd4j.linalg.factory.Nd4j;

/**
 * ADR-0205 Step 2 witness: verifies that slice-granular {@code STORE_AT} with {@code ROUND_ORDINAL} inside a
 * {@code LOOP} lowers to a slice-store stage part, runs bit-exact across {@code ALL_FLOATS} on both reference lanes
 * ({@code RefWholeLane} vs {@code RefStreamedLane}) and against {@code runRowGraphNatively}, and preserves
 * pre-existing sentinel slices in an output buffer larger than the loop's trip count.
 */
@Tag("fast")
@Tag("dsp")
public class RowGraphSliceStoreReferenceTest {

  @Test
  @Timeout(120)
  public void loopSliceStoreMatchesNativeReplayAndPreservesUntouchedSlices() {
    final String report = Nd4j.getNativeOps().kernelSpecPrimitiveConformanceReport();
    assertNotNull(report, "kernelSpecPrimitiveConformanceReport() returned null");
    assertFalse(report.isEmpty(), "kernelSpecPrimitiveConformanceReport() returned empty");

    final Map<String, String> p16Verdicts = new LinkedHashMap<>();
    final List<String> selfChecks = new ArrayList<>();
    for (String line : report.split("\n")) {
      if (line.startsWith("PRIMITIVE_CELL ROWGRAPH_SLICE_STORE:P16_loop_slice_store ")) {
        final String[] parts = line.trim().split("\\s+", 5);
        assertTrue(parts.length == 5, "Malformed PRIMITIVE_CELL line: " + line);
        p16Verdicts.put(parts[2], parts[4]);
      } else if (line.startsWith("ROW_GRAPH_SLICE_STORE_SELFCHECK ")) {
        selfChecks.add(line.trim());
      }
    }

    assertFalse(p16Verdicts.isEmpty(), "Missing PRIMITIVE_CELL lines for ROWGRAPH_SLICE_STORE:P16_loop_slice_store");
    for (Map.Entry<String, String> entry : p16Verdicts.entrySet()) {
      assertEquals("MATCH", entry.getValue(),
          "ROWGRAPH_SLICE_STORE:P16_loop_slice_store failed on " + entry.getKey() + ": " + entry.getValue());
    }

    assertEquals(1, selfChecks.size(), "Expected one ROW_GRAPH_SLICE_STORE_SELFCHECK line:\n" + report);
    final String check = selfChecks.get(0);
    assertTrue(check.contains("lowered=1"), "Expected slice store to lower: " + check);
    assertTrue(check.contains("slice_part=1"), "Expected slice_part=1: " + check);
    assertTrue(check.contains("eval=OK"), "Expected eval=OK: " + check);
    assertTrue(check.contains("slice0=1"), "Expected slice0=1: " + check);
    assertTrue(check.contains("slice1=1"), "Expected slice1=1: " + check);
    assertTrue(check.contains("slice2_preserved=1"), "Expected untouched sentinel slice 2 preserved: " + check);
  }
}
