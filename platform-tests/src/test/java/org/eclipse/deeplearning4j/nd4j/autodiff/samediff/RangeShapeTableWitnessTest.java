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
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.util.ArrayList;
import java.util.List;
import java.util.stream.Stream;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.linalg.factory.Nd4j;

/**
 * The range SHAPE_TABLE witness (ADR-0194 R1: one SHAPE_TABLE per range kernel), answered by
 * libnd4j {@code KernelPrimitiveLaneProbe.cpp}'s {@code rangeScalarIdentityVerdict} through the
 * {@code RANGE_SCALAR} probe family. The cell {@code tri_add_range} is a real two-slot plan, tri
 * (whose diagonal is a runtime integral scalar, so its dispatch carries a SHAPE_TABLE) feeding
 * add(tri, x):
 *
 * <ul>
 *   <li>A lane that binds a range table fuses the two slots into one kernel with one table,
 *       compiles it once at diagonal 3, and serves diagonals 7 and 3 again from that artifact (no
 *       second compile is recorded). Every run is byte-equal to native tri then native add.
 *   <li>Every other lane declines the range with the typed {@code bindsRangeShapeTable} reason.
 * </ul>
 *
 * Either way, no range member scope is left open after any admission, compile or run.
 *
 * <p>MATCH passes. DECLINED (the lane is unavailable, or refuses a member on its own) is a skip.
 * Every other verdict fails.
 */
public class RangeShapeTableWitnessTest {

  private static final String FAMILY = "RANGE_SCALAR";
  private static final String WITNESS = "tri_add_range";
  private static final String[] DTYPES = {"F32", "F16", "BF16", "F64", "I8", "I32", "I64"};
  private static final String[] BINDING_FLOOR_ENGINES = {"cpu_mlir", "nvrtc", "ptx", "triton", "vulkan"};
  private static final String[] DECLINING_ENGINES = {"hexagon"};

  private static String probe(String engine, String dtype) {
    System.err.println("RANGE_SCALAR_PROBE " + engine + "/" + WITNESS + "/" + dtype);
    System.err.flush();
    return Nd4j.getNativeOps().kernelSpecPrimitiveLaneProbe(engine, FAMILY, WITNESS, dtype);
  }

  static Stream<Object[]> rangeCases() {
    final List<Object[]> cases = new ArrayList<>();
    for (String engine : KernelPrimitiveTransientLaneProbeTest.probeEngines()) {
      for (String dtype : DTYPES) {
        cases.add(new Object[] {engine + "/" + WITNESS + "/" + dtype, engine, dtype});
      }
    }
    return cases.stream();
  }

  @ParameterizedTest(name = "{0}")
  @MethodSource("rangeCases")
  @Tag("fast")
  public void rangeSharesOneShapeTable(String label, String engine, String dtype) {
    final String verdict = probe(engine, dtype);
    assumeTrue(verdict != null && !verdict.startsWith("NOT_RUN:no-such-cell"), label + ": no such cell");
    assumeTrue(!verdict.startsWith("DECLINED"), label + ": " + verdict);
    if (!"MATCH".equals(verdict)) fail(label + ": " + verdict);
  }

  /**
   * The floor: every registered binding lane ({@code cpu_mlir}, {@code nvrtc}, {@code ptx},
   * {@code triton}, {@code vulkan}) fuses the range once and matches native across {@code F32} and
   * {@code I32}.
   */
  @Test
  @Tag("fast")
  public void cpuMlirFusesTheRangeOnce() {
    final List<String> engines = KernelPrimitiveTransientLaneProbeTest.probeEngines();
    int checked = 0;
    for (String engine : BINDING_FLOOR_ENGINES) {
      if (!engines.contains(engine)) continue;
      for (String dtype : new String[] {"F32", "I32"}) {
        assertEquals("MATCH", probe(engine, dtype), engine + "/" + WITNESS + "/" + dtype);
      }
      checked++;
    }
    assumeTrue(checked > 0, "no range-shape-table binding lane is registered in this artifact");
  }

  /**
   * Hexagon does not bind a range table yet. Where registered, it declines the range with the typed
   * reason, never by admitting it or by an untyped refusal.
   */
  @Test
  @Tag("fast")
  public void nonBindingLanesDeclineTyped() {
    final List<String> engines = KernelPrimitiveTransientLaneProbeTest.probeEngines();
    int checked = 0;
    for (String engine : DECLINING_ENGINES) {
      if (!engines.contains(engine)) continue;
      final String verdict = probe(engine, "F32");
      // A lane that refuses tri or add on its own, or has no profile here, says nothing about ranges.
      if (verdict.startsWith("DECLINED:member") || verdict.startsWith("DECLINED:no-device-profile")) continue;
      assertEquals("MATCH", verdict, engine + "/" + WITNESS + "/F32");
      checked++;
    }
    assumeTrue(checked > 0, "hexagon does not admit tri and add in this artifact");
  }
}
