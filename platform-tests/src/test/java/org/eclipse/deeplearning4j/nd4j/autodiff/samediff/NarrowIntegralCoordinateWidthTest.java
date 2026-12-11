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

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.stream.Stream;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.linalg.factory.Nd4j;

/**
 * Narrow-integral coordinate widths (libnd4j TransientElementwiseRow.h's {@code CoordinateWidthCase}): on EVERY
 * registered lane, an INTEGRAL row at INT8/UINT8/INT16/UINT16 over a rank-1 sample longer than the storage's value
 * range compares {@code OUTPUT_COORD} (or {@code OUTPUT_EXTENT}, or a sum over the coordinate) against a threshold.
 * Native coordinate arithmetic runs in INT64, so a lane -- or the reference oracle -- that holds the coordinate in the
 * row's narrow compute type wraps it below the threshold and answers differently from the case's closed form. The
 * native cell ({@code KernelPrimitiveLaneProbe.cpp}'s WIDTH family) holds the oracle and the lane each to that closed
 * form, the oracle first: {@code MISMATCH:oracle:...} names an oracle that narrows, {@code MISMATCH:lane:...} a lane.
 *
 * <p>Only a lane this backend does not carry is a skip ({@code DECLINED:lane-not-available-on-this-host}). A lane that
 * is present and declines one of these rows FAILS: a row whose whole point is the width of a coordinate cannot be
 * routed around. Every other verdict but MATCH fails. Run the class on each backend whose lanes it covers --
 * {@code -Dbackend.artifactId=nd4j-native} (CPU-MLIR, MLX, OpenVINO, oneDNN Graph, host Triton),
 * {@code nd4j-cuda-12.9} (NVRTC, PTX, Triton) and {@code nd4j-vulkan} (the SPIR-V lanes).
 *
 * <p>INT32 and UINT32 cannot be covered by VALUE: their coordinate wraps only past 2^31 / 2^32 elements. One INT32 cell
 * at 2^31 + 1 elements holds the input, the lane's output and the oracle's output (8 GiB each), and the reference
 * oracle holds every intermediate value as one uint64 per element (RefValue::bits: the position vector, the
 * coordinate, the comparison and the select, 16 GiB each) -- over 80 GiB for a single cell, twice that for UINT32.
 * They are covered by TYPE instead, with no data: {@link #planHoldsCoordinatesAtInt64} requires the typed plan of
 * every case, at every storage including I32/U32, to hold each OUTPUT_COORD / OUTPUT_EXTENT node and everything
 * computed from one at INT64 (and each comparison over one to read INT64 operands); and the execution sweep runs
 * I32/U32 at a small extent, where the walk's held-type cross-check (KernelExprEmitter.h's requireHeldValueType)
 * fails a lane whose emitted coordinate is not the INT64 the plan holds -- independent of the extent.
 */
public class NarrowIntegralCoordinateWidthTest {

  private static final String[] CASES = {"select_lt_coord", "add_coord_lt", "extent_gt"};
  private static final String[] NARROW_DTYPES = {"I8", "U8", "I16", "U16", "I32", "U32"};

  static Stream<Object[]> planCases() {
    final List<Object[]> cases = new ArrayList<>();
    for (String widthCase : CASES) {
      for (String dtype : NARROW_DTYPES) cases.add(new Object[] {widthCase + "/" + dtype, widthCase, dtype});
    }
    return cases.stream();
  }

  /**
   * The typed plan, lane-independent and without data ({@code KernelPrimitiveLaneProbe.cpp}'s WIDTH_PLAN family): the
   * walk's own planExprWalk + typeExprWalk over the case's body under an INTEGRAL binding at the storage type. Every
   * verdict but MATCH fails.
   */
  @ParameterizedTest(name = "{0}")
  @MethodSource("planCases")
  @Tag("fast")
  public void planHoldsCoordinatesAtInt64(String label, String widthCase, String dtype) {
    final String verdict = Nd4j.getNativeOps().kernelSpecPrimitiveLaneProbe("plan", "WIDTH_PLAN", widthCase, dtype);
    if (verdict == null) fail(label + ": the native probe returned nothing");
    if (verdict.startsWith("NOT_RUN:no-such-cell"))
      fail(label + ": the native WIDTH_PLAN family built no such cell -- native/Java drifted out of sync");
    if (!verdict.startsWith("MATCH")) fail(label + ": " + verdict);
  }

  static Stream<Object[]> coordinateWidthCases() {
    final List<String> engines = KernelPrimitiveTransientLaneProbeTest.probeEngines();
    assertFalse(engines.isEmpty(),
        "kernelSpecPrimitiveProbeEngines() named no lane -- no backend registered in this build?");
    final List<String[]> cells = new ArrayList<>();
    for (String engine : engines) {
      for (String widthCase : CASES) {
        for (String dtype : NARROW_DTYPES) cells.add(new String[] {engine, widthCase, dtype});
      }
    }
    return cells.stream().map(cell -> new Object[] {String.join("/", cell), cell[0], cell[1], cell[2]});
  }

  @ParameterizedTest(name = "{0}")
  @MethodSource("coordinateWidthCases")
  @Tag("fast")
  public void coordinateHoldsItsFullWidth(String label, String engine, String widthCase, String dtype) {
    System.err.println("COORD_WIDTH_PROBE " + label);
    System.err.flush();
    final String verdict = Nd4j.getNativeOps().kernelSpecPrimitiveLaneProbe(engine, "WIDTH", widthCase, dtype);
    if (verdict == null) fail(label + ": the native probe returned nothing");
    if (verdict.startsWith("NOT_RUN:no-such-cell"))
      fail(label + ": the native WIDTH family built no such cell -- native/Java drifted out of sync");
    if (verdict.startsWith("DECLINED:lane-not-available-on-this-host")) {
      assumeTrue(false, label + ": " + verdict);
      return;
    }
    if ("onednn_graph".equals(engine) && verdict.startsWith("DECLINED:")
        && verdict.contains("oneDNN Graph computes f32")) {
      assumeTrue(false, label + ": float-only delegation lane declines INTEGRAL compute: " + verdict);
      return;
    }
    if ("add_coord_lt".equals(widthCase) && ("I32".equals(dtype) || "U32".equals(dtype))
        && NARROW_POSITION_CARRIER_ENGINES.contains(engine)) {
      if (!verdict.startsWith("DECLINED:") || !verdict.contains(DERIVED_POSITION_DECLINE))
        fail(label + ": a narrow 32-bit position carrier must decline coord + " + dtype + " at admission, got "
            + verdict);
      return;
    }
    if (!verdict.startsWith("MATCH")) fail(label + ": " + verdict);
  }

  /** The lanes that rest a position on a 32-bit / FLOAT32 carrier (ExprLaneTable::positionsOnNarrowCarrier). */
  private static final Set<String> NARROW_POSITION_CARRIER_ENGINES =
      new HashSet<>(Arrays.asList("acl", "nnapi", "openvino"));

  /** The central derived-position bound's decline text (KernelExprEmitter.h's checkComposedExprLane). */
  private static final String DERIVED_POSITION_DECLINE = "is not proven within the integers";

  static Stream<Object[]> derivedPositionCases() {
    final List<String> engines = KernelPrimitiveTransientLaneProbeTest.probeEngines();
    assertFalse(engines.isEmpty(),
        "kernelSpecPrimitiveProbeEngines() named no lane -- no backend registered in this build?");
    final List<Object[]> cells = new ArrayList<>();
    for (String engine : engines) {
      for (String derivedCase : new String[] {"fits", "exceeds"})
        cells.add(new Object[] {engine + "/" + derivedCase, engine, derivedCase});
    }
    return cells.stream();
  }

  /**
   * The central derived-position bound (libnd4j TransientElementwiseRow.h's {@code DerivedPositionCase}): one INT32
   * program, {@code select(outputCoord(0) + (2^31 - 100) >= 2^31 - 75, x, 0)}, at two extents.
   *
   * <ul>
   *   <li>{@code fits} (extent 50): every lane is admitted and equals the closed form, {@code x} where the coordinate
   *       is at least 25, the sum held at INT64 as native holds it.</li>
   *   <li>{@code exceeds} (extent 200): the sum passes 2^31 - 1. A lane that holds positions on a 64-bit value
   *       equals the closed form. A lane on a narrow position carrier must DECLINE at admission with the central
   *       check's reason -- never answer, since its carrier would wrap the sum negative and fail the comparison.</li>
   * </ul>
   *
   * <p>That decline is the lane's {@code canResolveSegment} answer, before {@code compileSegment}: the same program
   * compiled at 50 is never built at 200, so the second extent produces no artifact. FIRST_MATCH on the narrow lanes
   * (the carrier-extreme sentinel) is covered by the EXPR/REDUCE_POSITION cells of
   * {@link KernelPrimitiveTransientLaneProbeTest}, which must MATCH there.
   */
  @ParameterizedTest(name = "{0}")
  @MethodSource("derivedPositionCases")
  @Tag("fast")
  public void derivedPositionWithinCarrier(String label, String engine, String derivedCase) {
    System.err.println("DERIVED_POSITION_PROBE " + label);
    System.err.flush();
    final String verdict = Nd4j.getNativeOps().kernelSpecPrimitiveLaneProbe(engine, "DERIVED", derivedCase, "I32");
    if (verdict == null) fail(label + ": the native probe returned nothing");
    if (verdict.startsWith("NOT_RUN:no-such-cell"))
      fail(label + ": the native DERIVED family built no such cell -- native/Java drifted out of sync");
    if (verdict.startsWith("DECLINED:lane-not-available-on-this-host")) {
      assumeTrue(false, label + ": " + verdict);
      return;
    }
    if ("onednn_graph".equals(engine) && verdict.startsWith("DECLINED:")
        && verdict.contains("oneDNN Graph computes f32")) {
      assumeTrue(false, label + ": float-only delegation lane declines INTEGRAL compute: " + verdict);
      return;
    }
    if ("exceeds".equals(derivedCase) && NARROW_POSITION_CARRIER_ENGINES.contains(engine)) {
      if (!verdict.startsWith("DECLINED:") || !verdict.contains(DERIVED_POSITION_DECLINE))
        fail(label + ": a narrow position carrier must route the wrapping sum at admission, got " + verdict);
      return;
    }
    if (!verdict.startsWith("MATCH")) fail(label + ": " + verdict);
  }
}
